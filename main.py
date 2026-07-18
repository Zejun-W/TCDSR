import os

from socialrec.config import parse_args
from socialrec.data import DataModule
from socialrec.trainer import Trainer
from socialrec.utils import fix_random_seed, setup_logger


def main():
    args = parse_args()
    os.environ['CUDA_VISIBLE_DEVICES'] = args.cuda
    fix_random_seed(args.seed)

    log_path = os.path.join(args.history_dir, args.dataset, f'{args.save_name}.log')
    logger = setup_logger(log_path)

    data_module = DataModule(args)
    data_module.load()

    trainer = Trainer(args, data_module, logger)
    trainer.train()


if __name__ == '__main__':
    main()
