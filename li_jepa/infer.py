"""Run one decision from an observation archive or a deterministic smoke input."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .policy import REPLAN, Policy, encode_text


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "--input", type=Path, help="NPZ with rgb, state, optional history and language"
    )
    mode.add_argument("--smoke", action="store_true", help="Use synthetic inputs to test loading")
    parser.add_argument(
        "--checkpoint", type=Path, help="Verified local policy.pt (default: HF Hub)"
    )
    parser.add_argument("--device", default="cpu", help="cpu or cuda[:index]")
    parser.add_argument("--instruction", help="Encode this text instead of reading a cached vector")
    parser.add_argument(
        "--siglip-dir", type=Path, help="Optional local SigLIP weights and tokenizer"
    )
    parser.add_argument("--output", type=Path, help="Save all actions and the latent as NPZ")
    args = parser.parse_args()
    if args.siglip_dir is not None and args.instruction is None:
        parser.error("--siglip-dir requires --instruction")
    if args.device == "cpu":
        torch.set_num_threads(1)
    if args.smoke:
        rgb = np.zeros((2, 128, 128, 3), np.uint8)
        state = np.zeros(12, np.float32)
        language = np.zeros(768, np.float32)
        language[0] = 1
        history = None
    else:
        with np.load(args.input, allow_pickle=False) as sample:
            if "rgb" not in sample or "state" not in sample:
                parser.error("--input needs rgb and state arrays")
            rgb, state = sample["rgb"], sample["state"]
            history = sample.get("history")
            language = sample.get("language")
    if args.instruction is not None:
        language = encode_text(args.instruction, args.siglip_dir)
    if language is None:
        parser.error("Provide --instruction or a language vector in the input NPZ.")
    pred = Policy(args.checkpoint, args.device).predict(rgb, state, language, history)
    if args.output:
        if args.output.suffix != ".npz":
            parser.error("--output must end in .npz")
        if args.input is not None and args.input.resolve() == args.output.resolve():
            parser.error("--output must differ from --input")
        np.savez(args.output, actions=pred.actions, intent=pred.intent)
    print(
        json.dumps(
            {
                "synthetic": args.smoke,
                "actions_shape": pred.actions.shape,
                "intent_shape": pred.intent.shape,
                "execute_first": REPLAN,
                "first_action": pred.actions[0].tolist(),
            }
        )
    )


if __name__ == "__main__":
    main()
