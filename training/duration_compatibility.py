"""Certify the two exact trainer revisions eligible for a warmup-duration comparison."""
ORIGINAL_TRAINER = "f5532326460f230850380c487132f8b914c8c978ba3e17d9723380e287b49fbf"
ALIGNED_TRAINER = "00fc95c77d8761d433dcdcded1053db48bbe7c0770a7dd93be7112e5f879c696"


def common_trainer_sources(signature):
    observed=dict(signature["source_sha256"])
    actual=observed["train_reserve.py"]
    joint=signature["joint_steps"]
    warm=signature["warmup_steps"]
    if actual==ORIGINAL_TRAINER:
        valid=warm==joint and signature.get("joint_cursor_start_step") is None
    elif actual==ALIGNED_TRAINER:
        valid=warm==2*joint and signature.get("joint_cursor_start_step")==joint
    else:
        valid=False
    if not valid or joint<1:
        raise ValueError("Duration selection requires the exact original or aligned trainer and matched joint data cursors")
    observed["train_reserve.py"]={"one_pass":ORIGINAL_TRAINER,"two_pass":ALIGNED_TRAINER}
    return observed
