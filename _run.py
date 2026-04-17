import gc
import time

import torch

from ATIO import ATIO
from Utility.dataset import MMDataLoader
from m3ae_model import M3AE_TAV


def _run(args, num_workers=4):
    dataloader = MMDataLoader(args, num_workers=num_workers)
    model = M3AE_TAV(args).to(args.device)
    trainer = ATIO().getTrain(args)

    if args.mode == "test":
        state_dict = torch.load(args.model_save_path, map_location=args.device)
        model.load_state_dict(state_dict, strict=True)
        results = trainer.do_test(model, dataloader["test"], mode="TEST")
    else:
        results = trainer.do_train(model, dataloader)

    del model
    if args.device.type == "cuda":
        torch.cuda.empty_cache()
    gc.collect()
    time.sleep(0.5)
    return results
