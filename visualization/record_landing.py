"""Record high-resolution landing episodes as animated GIFs or video."""

from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
from PIL import Image
from stable_baselines3 import PPO

from environment.lunar_lander import make_rocket_env


def record_landing(
    model_path: str,
    output_path: str = "visualization/landing_demo.gif",
    n_episodes: int = 1,
    seed: int = 42,
    fps: int = 50,
):
    """Run agent and record frames into an animated GIF or video."""
    print(f"Loading agent: {model_path}")
    model = PPO.load(model_path)

    env = make_rocket_env(
        env_id="LunarLander-v3",
        render_mode="rgb_array",
        use_reward_shaping=False,
        seed=seed,
    )

    all_frames = []

    for ep in range(n_episodes):
        obs, info = env.reset(seed=seed + ep)
        done = False
        step = 0
        ep_frames = []

        while not done and step < 1000:
            frame = env.render()
            if frame is not None:
                ep_frames.append(Image.fromarray(frame))

            action, _ = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            step += 1

        print(f"Episode {ep + 1}: {len(ep_frames)} frames captured. Success={info.get('is_success')}")
        all_frames.extend(ep_frames)

    env.close()

    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)

    if out_file.suffix.lower() == ".gif":
        if all_frames:
            # Subsample slightly if very long to keep file lightweight
            step_skip = 1 if len(all_frames) < 600 else 2
            sampled_frames = all_frames[::step_skip]
            duration = int(1000 / (fps / step_skip))

            sampled_frames[0].save(
                out_file,
                save_all=True,
                append_images=sampled_frames[1:],
                duration=duration,
                loop=0,
                optimize=True,
            )
            print(f"Landing animation saved to: {out_file}")
    else:
        # Fallback to GIF if format is not mp4 or save frames
        print(f"Saving as GIF to: {out_file.with_suffix('.gif')}")
        record_landing(
            model_path=model_path,
            output_path=str(out_file.with_suffix(".gif")),
            n_episodes=n_episodes,
            seed=seed,
            fps=fps,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Record Rocket Landing Agent")
    parser.add_argument("--model", type=str, required=True, help="Path to .zip model")
    parser.add_argument("--output", type=str, default="visualization/landing_demo.gif", help="Output GIF path")
    parser.add_argument("--episodes", type=int, default=1, help="Episodes to record")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")

    args = parser.parse_args()
    record_landing(
        model_path=args.model,
        output_path=args.output,
        n_episodes=args.episodes,
        seed=args.seed,
    )

