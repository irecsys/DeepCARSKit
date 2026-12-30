
# @Author : Yong Zheng


"""Parse repeated YAML paths and command-line overrides for an experiment."""

import argparse
import sys
import time
from deepcarskit.quick_start import run
from logging import getLogger



if __name__ == '__main__':
    logger = getLogger()
    t0 = time.time()
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--config_files", action="append", metavar="PATH",
                        help="YAML file, repeat for additional files. Quote paths containing spaces.")
    args, overrides = parser.parse_known_args()
    if any(not token.startswith("--") or "=" not in token for token in overrides):
        parser.error("Use --key=value for overrides and --config_files PATH for each file")
    sys.argv[1:] = overrides
    run(config_file_list=args.config_files or ["config.yaml"])
    t1 = time.time()
    total = t1 - t0
    logger.info('time cost: '+ f': {total}s')