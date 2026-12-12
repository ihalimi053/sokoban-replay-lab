"""Line-oriented terminal play using the same engine as replay."""

import argparse
from pathlib import Path

from .engine import Game, replay

DEMO = "#######\n#     #\n# @$ .#\n#     #\n#######"


def main() -> None:
    parser = argparse.ArgumentParser(description="Sokoban: U/D/L/R, reset, save, quit")
    parser.add_argument("board", nargs="?", type=Path)
    parser.add_argument("--budget", type=int, default=100)
    parser.add_argument("--replay", help="Replay an exact string of U/D/L/R attempts and exit")
    parser.add_argument("--save", type=Path, default=Path("replay.json"))
    args = parser.parse_args()
    try:
        board = args.board.read_text() if args.board else DEMO
        game = (replay(board, args.replay, args.budget) if args.replay is not None
                else Game(board, args.budget))
    except (OSError, ValueError, RuntimeError) as error:
        parser.error(str(error))
    if args.replay is not None:
        try:
            args.save.write_text(game.to_json() + "\n")
        except OSError as error:
            parser.error(f"Save failed: {error}")
        print(game.observe())
        return
    while True:
        observation = game.observe()
        print(f"\n{observation.board}\nRemaining: {observation.remaining}")
        if observation.solved:
            print("Solved!")
        elif observation.truncated:
            print("Budget exhausted.")
        if observation.deadlocked:
            print("Non-goal corner deadlock detected.")
        try:
            command = input("U/D/L/R, reset, save, quit > ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return
        if command.lower() == "quit":
            return
        if command.lower() == "reset":
            game.reset()
        elif command.lower() == "save":
            try:
                args.save.write_text(game.to_json() + "\n")
                print(f"Saved {args.save}")
            except OSError as error:
                print(f"Save failed: {error}")
        elif observation.terminated or observation.truncated:
            print("Reset to play again.")
        else:
            print(game.step(command.upper()).result)


if __name__ == "__main__":
    main()
