from model.MA3E import MA3ETrainer

__all__ = ["ATIO"]


class ATIO:
    def __init__(self):
        self.TRAIN_MAP = {
            "DLF": MA3ETrainer,
        }

    def getTrain(self, args):
        if args.model_name not in self.TRAIN_MAP:
            raise KeyError(f"Unsupported model_name: {args.model_name}")
        return self.TRAIN_MAP[args.model_name](args)
