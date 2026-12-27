import torch
import torch.nn.functional as f
from deep_sort.detection import Detection
from sklearn import preprocessing as sklearn_preprocessing
from application_util import preprocessing
from sklearn.utils.extmath import softmax
from . import linear_assignment
from application_util import visualization
from Tools.linear_assignment import sklearn_linear_assignment
import cv2
import numpy as np
import config as C
from association.matrix import affinity, assignment

class Update():
    def __init__(self, seq, mvtracker, display, model=None):
        # model指深度匈牙利网络
        self.model=model
        # 存储多视角视频在每个视角下的信息，seq是个dict{view:info}
        self.seq = seq
        # 存储多视角视频的所有视角编号名称
        self.view_ls = mvtracker.view_ls
        # mvtracker为mvtracker类对象，用于多视角下跟踪
        self.tracker = mvtracker
        self.display = display
        # 定义检测框的最小置信度
        self.min_confidence = 0.8
        # 定义检测框的最大重叠度
        self.nms_max_overlap = 1.0
        # 定义检测框最小高度
        self.min_detection_height = 0
        # 自适应温度softmax的两个参数
        self.delta = 0.5
        self.epsilon = 0.1
        # self.epsilon = 0.5
        # result是dict，{view:该视角下每帧中每个轨迹的标注框位置}
        self.result = {key: [] for key in self.view_ls}
        matrix = [[]]

    # 按照帧号保留该帧检测框高度>min_height的框
    def create_detections(self, detection_mat, frame_idx, min_height=0):
        # detection_mat是关于检测结果的矩阵，每一行是一个检测结果包括：帧号、框id、框位置（tlwh）、框的置信度、框对应的特征向量等
        # 若没有检测结果，则该帧也一定没有检测结果
        if len(detection_mat) == 0:
            return []
        # 获得每一行检测结果所对应的帧号
        frame_indices = detection_mat[:, 0].astype(int)
        # 只要frame_idx帧的检测结果
        mask = frame_indices == frame_idx

        detection_list = []
        # 取出frame_idx帧的检测结果
        for row in detection_mat[mask]:
            bbox, confidence, feature, id = row[2:6], row[6], row[10:], row[1]
            if bbox[3] < min_height:
                continue
            # 只要检测框高度>min_height的框，生成Detection类对象
            detection_list.append(Detection(bbox, confidence, feature, id))
        return detection_list

    # 对于create_detections函数得到的检测结果进行置信度筛选和nms抑制，该函数需给出明确的视角view
    def select_detection(self, frame_idx, view):
        detections = self.create_detections(
            self.seq[view]["detections"], frame_idx, self.min_detection_height)
        # 只保留view视角下frame_idx帧中检测框置信度>=min_confidence的框
        detections = [d for d in detections if d.confidence >= self.min_confidence]

        # Run non-maxima suppression.
        # 获取保留下的每个框的位置
        boxes = np.array([d.tlwh for d in detections])
        # 获取保留下的每个框的置信度
        scores = np.array([d.confidence for d in detections])
        # 去重检测框中重叠面积大且置信度低的框，返回保留下标
        indices = preprocessing.non_max_suppression(boxes, self.nms_max_overlap, scores)
        detections = [detections[i] for i in indices]
        return detections

    @torch.no_grad()
    def frame_matching(self, frame_idx):
        features, sizes, current, history = [], [], {}, {}
        for view in self.view_ls:
            tracker = self.tracker.mvtrack_dict[view]
            tracker.detections = self.select_detection(frame_idx, view)
            tracker.this_frame_detect_id = [det.id for det in tracker.detections]
            recent = [track for track in tracker.tracks
                      if track.time_since_update == 0 and track.is_confirmed()]
            tracker.last_frame_trackid = [track.track_id for track in recent]
            if recent:
                history[view] = len(sizes)
                features.extend(track.last_feature for track in recent)
                sizes.append(len(recent))
            current[view] = len(sizes)
            if tracker.detections:
                features.extend(det.feature for det in tracker.detections)
            else:
                features.append(np.zeros(self.feature_dim, dtype=np.float32))
            sizes.append(max(1, len(tracker.detections)))

        merged = torch.as_tensor(np.asarray(features), dtype=torch.float32, device=self.device)
        _, _, matrix = affinity(merged, sizes)
        scores = self.model(matrix.unsqueeze(0))[0]
        scores = (scores + scores.T) / 2
        blocks = [row.split(sizes, dim=1) for row in scores.split(sizes, dim=0)]

        hook = getattr(self, "cross_view_hook", None)
        if hook is not None:
            left, right = self.view_ls
            i, j = current[left], current[right]
            detections = [self.tracker.mvtrack_dict[v].detections for v in (left, right)]
            if all(detections):
                blocks = [list(row) for row in blocks]
                blocks[i][j] = hook(frame_idx, blocks[i][j], detections)
                blocks[j][i] = blocks[i][j].T

        def match(block):
            return assignment(block, C.inference_global_threshold).numpy()

        for view, index in current.items():
            tracker = self.tracker.mvtrack_dict[view]
            tracker.time_assign_matrix = match(blocks[history[view]][index]) if view in history else None
        self.tracker.update({
            view: {target: match(blocks[i][j]) for target, j in current.items()}
            for view, i in current.items()
        })

    def frame_callback(self, frame_idx):
        # 当当前视频帧号是10（C.RENEW_TIME）的倍数时，re_matching=True；否则re_matching=False
        if C.RENEW_TIME:
            re_matching = frame_idx % C.RENEW_TIME == 0
        else:
            re_matching = 0
        # 遍历多视角视频中的每个视角
        for view in self.view_ls:
            # 对该视角当前时刻所有confirmed和Tentative的轨迹进行卡尔曼滤波预测
            self.tracker.mvtrack_dict[view].predict()
            # 每个视角在该帧进行级联匹配和iou匹配
            # 当re_matching=False时，matches是级联匹配和iou匹配匹配成功的匹配对，matches_backup是空
            # 当re_matching=True时，matches是空，matches_backup是级联匹配和iou匹配匹配成功的匹配对，同时unmatched_tracks和unmatched_detections也会算上之前匹配成功的轨迹和目标
            # pre_update会对各视角tracker的self.matches,unmatched_tracks,unmatched_detections,matches_backup进行更新，其中涉及轨迹的会以轨迹id的形式表现，涉及detection的会以数组下标形式表现
            # 第一个视角固定认为时序匹配的匹配结果正确，保证所有视角里至少有一个视角matches不为空，使spatial_association有意义
            if view == self.view_ls[0]:
                self.tracker.mvtrack_dict[view].pre_update(False)
            else:
                if C.inference_mode == 'association_and_tracking':
                    self.tracker.mvtrack_dict[view].pre_update(re_matching)
                elif C.inference_mode == 'without_tracking':
                    self.tracker.mvtrack_dict[view].pre_update(True)
                elif C.inference_mode == 'without_association':
                    self.tracker.mvtrack_dict[view].pre_update(False)
                else:
                    print('Wrong inference mode!')

        # 对所有视角进行视角间检测目标的匹配，得到各个视角的possible_matches，并且从unmatched_detections中去掉可能匹配对中的目标
        # 空间关联只考虑各视角没匹配的detection可能根据其它视角能否有相匹配的轨迹id，而不考虑已匹配上的detection与其他视角detection是同一目标时两者关联轨迹是否是同一个；也不考虑两者不是同一目标时两者关联轨迹是否不同
        # 同时在算possible_matches时，也与第一个匹配的detection关联的轨迹id配对（非最优解）
        # TODO 此处可以改进匹配轨迹id策略
        # print('')
        for view in self.view_ls:
            linear_assignment.spatial_association(self.tracker, view)
            # 对所有视角的tracker调用各自的update函数
            self.tracker.mvtrack_dict[view].update()

        track_ls = []
        # 获取所有视角中的全部匹配对，包括matches、matches_backup、possible_matches
        for view in self.view_ls:
            track_ls += self.tracker.mvtrack_dict[view].matches

        # 获取所有视角中全部匹配对中的所有轨迹id
        track_ls = [i[0] for i in track_ls]
        for view in self.view_ls:
            for track_ in track_ls:
                if track_ in self.tracker.mvtrack_dict[view].unmatched_tracks:
                    # 只要所有视角中有一个视角中有该轨迹，则该视角就不把该轨迹放入unmatched_tracks中，即认为该轨迹在该视角的后续帧中很有可能出现，该轨迹不会调用轨迹删除函数
                    self.tracker.mvtrack_dict[view].unmatched_tracks.remove(track_)

        for view in self.view_ls:
            self.tracker.mvtrack_dict[view].last_update()







    def frame_display(self, vis, frame_idx, view):

        # Update visualization.
        # 若进行可视化(display=true)
        if self.display:
            # 获得view视角下第frame_idx帧图片的位置，并根据位置读取图片
            image = cv2.imread(
                self.seq[view]["image_filenames"][frame_idx - self.seq[view]["min_frame_idx"]], cv2.IMREAD_COLOR)
            vis.set_image(image.copy(), view, str(frame_idx))
            # 画出view视角下第frame_idx帧所有轨迹的位置
            vis.draw_trackers(self.tracker.mvtrack_dict[view].tracks)

        # Store results.
        # 将该视角下该帧的所有轨迹位置存储下来
        for track in self.tracker.mvtrack_dict[view].tracks:
            # 只有confirmed状态和该视角最多失配1次轨迹才画出轨迹，记录这些轨迹的位置放入result
            if not track.is_confirmed() or track.time_since_update > 1:
                continue
            bbox = track.to_tlwh()
            self.result[view].append([
                frame_idx, track.track_id, bbox[0], bbox[1], bbox[2], bbox[3]])

    def run(self):
        if self.display:
            visualizer = visualization.Visualization(self.seq, update_ms=5)
        else:
            visualizer = visualization.NoVisualization(self.seq)
        print('start inference...')
        visualizer.run(self.frame_matching, self.frame_callback, self.frame_display)
