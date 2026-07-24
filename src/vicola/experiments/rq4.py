from .common import execute_rq

RQ_NAME = "rq4"


def run(config, output_dir, **kwargs):
    return execute_rq(RQ_NAME, config, output_dir, **kwargs)
