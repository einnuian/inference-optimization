"""Fixed step-256 checkpoints used in the paired width comparison."""
# The replay receipts are 14392553 for the history models and 14391176 for
# the denser original. Both include the same three original control hashes.
COHORTS = {
    "retrieval-width-42": {
        "compact": (
            "pilot/fe87a3d5e11bd112d54303201dcc4ac45e433f57/prefix-matched-64",
            "prefix-256",
            "02b8bce8e5f9bf646ef27bffeddcdb34aaf4a5123eb0eed05f736123031fcd53"),
        "compact-read": (
            "pilot/e9f164bf288a759e23ef4bf09e09c9fbf256e97e/prefix-matched-64-same-row",
            "prefix-same-row-64-256",
            "c8861a7a4a06b8fdb24ca01e57502ef479e30906bb3c82043b6bfb30693f3bd4"),
        "compact-adapter": (
            "pilot/9dc735ccc8db178ee7f9ba7ed40862ed6da12ca4/prefix-matched-64-adapter",
            "prefix-adapter-64-256",
            "b230bfc0c198d89c904bd4f347a066da838b103191d3d3cf6c6029e0d1238e9b"),
        "compact-dense": (
            "pilot/d259a58dcc671131beb2ff7dba35a1c60bd4a1b3/prefix-matched-512",
            "prefix-matched-512-256",
            "97ba9f58be8e611733b7dfdaa5f5026e1cf996b910e1d07fcd0243f9202228c7"),
    },
    "retrieval-width-43": {
        "compact": (
            "pilot/cd5d1b62374222c4547d6e74ab077342917c8f41/prefix-matched-64-seed-43",
            "prefix-matched-64-init43-256",
            "e78046f1b2da74f132151d21b4c99ad939877d693097232342f8d03ff928069f"),
        "compact-read": (
            "pilot/9dc735ccc8db178ee7f9ba7ed40862ed6da12ca4/prefix-matched-64-same-row-seed-43",
            "prefix-same-row-64-init43-256",
            "6fe8650bd0c36bee2574774b0770b8023cd7062a874023fb0e51ab9a7bdc905c"),
        "compact-adapter": (
            "pilot/9dc735ccc8db178ee7f9ba7ed40862ed6da12ca4/prefix-matched-64-adapter-seed-43",
            "prefix-adapter-64-init43-256",
            "d7e018c661fc6c6c0d9d0b078718cb18b7f3d9582c4e393bec0fc1b9311dccb1"),
        "compact-dense": (
            "pilot/cd5d1b62374222c4547d6e74ab077342917c8f41/prefix-matched-512-seed-43",
            "prefix-matched-512-init43-256",
            "1156e3c2323d506f32a7dff420ac03a36b03c3dc004207e2ca1ae9368deb712b"),
    },
    "retrieval-width-44": {
        "compact": (
            "pilot/cd5d1b62374222c4547d6e74ab077342917c8f41/prefix-matched-64-seed-44",
            "prefix-matched-64-init44-256",
            "8c81545141cc7782eb57eb54ae997bc90cb358668083f50454adc803e2db7f88"),
        "compact-read": (
            "pilot/9dc735ccc8db178ee7f9ba7ed40862ed6da12ca4/prefix-matched-64-same-row-seed-44",
            "prefix-same-row-64-init44-256",
            "fc5db7df13e5b3dbe513a177a480d7e88ac7e48157b02c6ceb118fd6e45fe96a"),
        "compact-adapter": (
            "pilot/9dc735ccc8db178ee7f9ba7ed40862ed6da12ca4/prefix-matched-64-adapter-seed-44",
            "prefix-adapter-64-init44-256",
            "38891fb747d4209c35f84609f4d83943204ced44b8f411144c5d46ea26ba95ee"),
        "compact-dense": (
            "pilot/cd5d1b62374222c4547d6e74ab077342917c8f41/prefix-matched-512-seed-44",
            "prefix-matched-512-init44-256",
            "f45ee4fbaffc5fe82b0fb9394610e5ecd007d5d4271ef397c1be45e394cc082f"),
    },
}
