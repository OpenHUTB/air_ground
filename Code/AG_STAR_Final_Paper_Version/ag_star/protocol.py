"""Dataset names, backbone assignments and paper protocol constants."""

DATASETS = {"mvmhat": "MvMHAT", "cvmht": "CVMHT_AAAI20", "agpedtrack-sim": "AGPedTrack-Sim"}
MANIFESTS = {"mvmhat": ("MvMHAT.json", "7c958fbb04df7dd38c407936e85d2fe597b7f2b22e7b73713e022a604b0746ef"),
             "cvmht": ("CVMHT.json", "84cf01c07cbc7d5d383e894957174bfbcddae4b54a4427bcd2206a3ba4935909"),
             "agpedtrack-sim": ("agpedtrack_manifest.json", "b5e680183bb3ea0e7093b7573526f98aff2652533b4e1ec032fde4e9685caf05")}
AUTHOR_FC_SHA = "86cc0afea19e01e9a7c0c7fccf88bdc3c2dc479e30f040844036e171107c1649"
AUTHOR_VIT_SHA = "0f9a2bb34623d58b057253635108aa18342f050338bae853ed47bf04937ebd9d"
METRICS = ("AIDP", "AIDR", "AIDF1", "MHAA", "IDP", "IDR", "IDF1", "MOTA", "HOTA", "IDSW",
           "A", "F", "S@5", "S@10", "S@30")
FC_SEED = 42
CVSR_SEED = 101


# These revisions differ only in path layout. Older checkpoints record their hashes.
LEGACY_MANIFESTS = {
    "mvmhat": ("25491ea554534a5d4c2d0bb21655292061c3857f1632cb5d78adedf6e4849fe1",),
    "cvmht": (
        "085e7f9c80913cf1c5e925beded34c0c98ecb75c2789e21262090837fe73436f",
        "1a5e3721acad2cba0935c386777ec08101a575a3c3ac0825ed2c6ae41b2887e9",
    ),
}

GROUPS = {
    "mvmhat": "author",
    "cvmht": "3d-lens",
    "agpedtrack-sim": "3d-lens",
}
