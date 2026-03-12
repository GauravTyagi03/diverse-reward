import argparse
import json
import os
from pathlib import Path

import tinker


def save_sampler_path_from_checkpoint(
    state_checkpoint: str,
    output_json_path: str = "evals/sampler_path.json",
    sampler_name: str = "sampler_from_state",
) -> str:

    service_client = tinker.ServiceClient(api_key="tml-fiepUsXS60NEu2QKA2rfVojvYVGCywNIo4wggaFsEZCPTgEovlHVNB59AmBNc69iFAAAA")

    training_client = service_client.create_lora_training_client(
        base_model="Qwen/Qwen3-8B",
        rank=32,
    )

    training_client.load_state(state_checkpoint).result()
    save_future = training_client.save_weights_for_sampler(name=sampler_name)
    sampler_path = save_future.result().path

    output_path = Path(output_json_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(
            {
                "state_checkpoint": state_checkpoint,
                "sampler_path": sampler_path,
            },
            indent=2,
        )
        + "\n"
    )

    print(f"Your new sampler path is: {sampler_path}")
    print(f"Saved sampler path JSON to: {output_path}")
    return sampler_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "state_checkpoint",
        help="Tinker state checkpoint path (e.g. tinker://.../weights/000050)",
    )
    parser.add_argument(
        "--output-json-path",
        default="evals/sampler_path.json",
        help="Where to write the exported sampler metadata JSON",
    )
    parser.add_argument(
        "--sampler-name",
        default="sampler_from_state",
        help="Name to use when saving sampler weights",
    )
    args = parser.parse_args()

    save_sampler_path_from_checkpoint(
        state_checkpoint=args.state_checkpoint,
        output_json_path=args.output_json_path,
        sampler_name=args.sampler_name,
    )