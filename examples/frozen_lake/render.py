# import packages
from pathlib import Path
import torch
from typing import List, Tuple, Dict

# import modules
from uqrl.envs import FrozenLakeEnv
from uqrl.core import TensorSpec


# Transition Specification

in_keys: List[Tuple[str]] = [
    ("state"),
    ("action"),
    ("next","reward"),
    ("next","state"),
    ("next","terminated")
    ]

transition: Dict[str, Dict] = {
    "state": {},
    "action": {},
    "next": {
        "reward": TensorSpec,
        "state": TensorSpec,
        "terminated": TensorSpec
    }
}



def main() -> None:
    """Follow a fixed route so each arrow has a predictable effect."""
    env = FrozenLakeEnv(is_slippery=False)
    current = env.reset()
    frames = [env.render(current)]
    print(env.render(current, mode="ansi"))

    # Right, right, down, down, down, right.
    for action in (2, 2, 1, 1, 1, 2):
        current["action"] = torch.tensor(action)
        transition = env.step(current)
        successor = transition["next"]
        frames.append(env.render(successor))
        print(
            f"{current['state'].item()} -> {successor['state'].item()}"
            f"   reward={successor['reward'].item()}"
        )
        if successor["done"].item():
            break
        current = successor.exclude(*env.reward_keys)
    env.close()

    folder = Path(__file__).parent / "assets"
    folder.mkdir(exist_ok=True)
    frames[0].save(folder / "frozen_lake.png")
    frames[0].save(
        folder / "frozen_lake.gif",
        save_all=True,
        append_images=frames[1:],
        duration=[650] * (len(frames) - 1) + [1600],
        loop=0,
    )


if __name__ == "__main__":
    main()
