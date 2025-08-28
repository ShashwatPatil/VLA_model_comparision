# VLA Model Comparison: OpenPi Pi0 vs NVIDIA GR00T N1.5

In this comparison, I evaluate the inference accuracy of two **Visual-Language-Action (VLA)** models: **OpenPi’s Pi0** and **NVIDIA’s GR00T N1.5**, both fine-tuned on a custom dataset of 40+ episodes collected on the **SO101 Arm**.  

A VLA model is a multimodal policy that takes in **RGBD (depth optional)** inputs, **natural language instructions** (e.g., *“pick up the keys”*), and the **robot’s state**, then predicts the robot’s next actions.

---

## Training & Evaluation Setup

- Both models were trained for **10K steps**.
- Dataset: **50 episodes** of a table-cleaning task (random objects like keys, pens, batteries).  
  - Train/Test split: **40/10 episodes** (80/20).  
  - Captured using a **dual-camera setup** (wrist cam: 640×480, laptop cam: 1920×1080).  
  - Recorded with **dora-dataset-record** in **LeRobot V2** format.  

Fine-tuning was performed with **LoRA (Low-Rank Adaptation)** on both models, taking ~6–7 hours each for 10K steps.

For evaluation i used the open-loop eval script withing GR00T, had to modify it to evaluate PI0. The original script evaluated on first 100 steps, which i changed to full episode length.

> **Hardware note:**  
> Pi0 requires ~8GB VRAM, GR00T ~6GB VRAM to run inference and about 24GB to fine-tune on LoRA. My laptop only has 4GB VRAM, so I had to rely on external resources for training and was only able to run open-loop evaluations. 

### My dataset, trained models and eval results

Train Dataset: https://huggingface.co/datasets/SGPatil/so101_table_cleanup     
Test Dataset: https://huggingface.co/datasets/SGPatil/so101_table_cleanup_2    

pi0 lora fine-tuned model: https://huggingface.co/SGPatil/pi0_so101_table_cleanup_checkpoints   
gr00t fine-tuned model: https://huggingface.co/SGPatil/GR00T-N1.5-SO101-finetune-table-cleanup

evaluation results for pi0: https://huggingface.co/SGPatil/eval_pi0_so101   
evaluation results for gr00t: https://huggingface.co/SGPatil/eval_groot_n1.5_so101

## Results

### 1. Accuracy (MSE & MAE)

- **GR00T N1.5 consistently outperformed Pi0** across all test episodes.  
- Average MSE (angular error in predicted actions):  
  - **GR00T N1.5:** 64°  
  - **OpenPi Pi0:** 92.6°  
- GR00T achieved **43% better accuracy** than Pi0.  

![groot vs pi0](./media/groot_vs_pi0.png)  
<p align="center"><em>Overall MSE and MAE Comparison</em></p>  

![trajectory_error_openpi.png](./media/trajectory_error_openpi.png)  
![trajectory_error_groot.png](./media/trajectory_error_groot.png)  
<p align="center"><em>Single Trajectory Comparison: GR00T vs Pi0</em></p>  


### 2. Inference Time

- **GR00T N1.5:** 104 ms
- **OpenPi Pi0:** 153 ms

![inference_time_openpi.png](./media/inference_time_openpi.png)  
![inference_time_groot.png](./media/inference_time_groot.png)  
<p align="center"><em>Inference Time Comparison</em></p>  


### 3. Ease of Use

- **GR00T N1.5**  
  - Easier to configure and extend for new robots.  
  - Good documentation and many examples for different types of robots. eg. quadrupeds, humanoids and arms.
  - Adding new robot modalities is straightforward.
  - It required about 25GB of Vram.

- **OpenPi Pi0**  
  - Requires manual additions to policy/config files for new robots.  
  - More steps to adapt to non-ALOHA/DROID robots, but manageable.  
  - Training requires about 23GB Vram (80GB for full fine-tuning).

## Fine-Tuning Process

### OpenPi Pi0

- Install **OpenPi** from GitHub.  
- Add custom policy [SO101 Policy](#so101-policy) and config class [LerobotSO101Config](#lerobotso101config)

- Register the config in `config.py`.  
- Precompute dataset normalization stats:  

```bash
python3 scripts/compute_norm_stats.py --config-name pi0_so101_lora
```

- Start training:  

```bash
python3 scripts/train.py pi0_so101_lora --exp-name=so101_experiment --overwrite
```


### NVIDIA GR00T N1.5

- Install **Isaac-GR00T** from GitHub.  
- Convert dataset into **LeRobot format** and create a [modality JSON](#modalityjson).  
- Add dataclass for SO101 dual-cam setup (or reuse existing) [So101DualCamDataConfig](#so101dualcamdataconfig).
 
- Train with:  

```bash
python3 scripts/gr00t_finetune.py \
  --dataset-path path_to/dataset/ \
  --num-gpus 1 \
  --batch-size 64 \
  --output-dir ~/so101-checkpoints \
  --max-steps 10000 \
  --data-config so101_dualcam \
  --video-backend torchvision_av \
  --no-tune_diffusion_model
```

- Run evaluation:  

```bash
python3 scripts/eval_policy.py --plot \
   --embodiment_tag new_embodiment \
   --model_path ./so101-checkpoints \
   --data_config so101_dualcam \
   --dataset_path path_to/test_dataset/ \
   --video_backend torchvision_av \
   --modality_keys single_arm gripper
```

---

## Conclusion

- **GR00T N1.5** is overall the better model for my setup:  
  - **43% higher accuracy**  
  - **~32% faster inference**  
  - **Simpler to adapt and fine-tune**  

- **OpenPi Pi0** is still strong, especially given its generality, but harder to adapt and GR00T has support for multiple types of robots and not just arms, which makes it better for more general use.  

Both models showed strong results on a small dataset (50 episodes), but **GR00T N1.5 is clearly more practical and easy to use** from a deployment perspective.


---

###### SO101 Policy
This need to be added inside `src/openpi/policies/your_robot_policy.py`
<details>
<summary><code>so101_policy.py</code></summary>

```python3
import dataclasses

import numpy as np

from openpi import transforms
from openpi.models import model as _model


def _parse_image(image) -> np.ndarray:
    """Parse and validate image format."""
    image = np.asarray(image)

    # Convert to uint8 from float
    if np.issubdtype(image.dtype, np.floating):
        if image.max() <= 1.0:
            image = (255 * image).astype(np.uint8)
        else:
            image = image.astype(np.uint8)

    # Ensure we have a proper image shape, pi0 expects it in (H, W, C)
    if image.ndim == 3 and image.shape[0] == 3:
        # Convert from CHW to HWC
        image = np.transpose(image, (1, 2, 0))
    elif image.ndim != 3 or image.shape[2] not in [1, 3, 4]:
        raise ValueError(
            f"Invalid image shape: {image.shape}. Expected (H, W, C) where C is 1 (Mono), 3 (RGB), or 4 (Depth)."
        )

    return image


@dataclasses.dataclass(frozen=True)
class SO101Inputs(transforms.DataTransformFn):
    # The action dimension of the model. Will be used to pad state and actions.
    action_dim: int
    model_type: _model.ModelType = _model.ModelType.PI0

    def __call__(self, data: dict) -> dict:
        state = transforms.pad_to_dim(data["state"], self.action_dim)

        # Parse and validate the image
        front_image = _parse_image(data["images"]["front"])
        laptop_image = _parse_image(data["images"]["laptop"])

        # Provide all expected camera views
        images = {
            "base_0_rgb": front_image,  # Main camera
            "left_wrist_0_rgb": laptop_image,
            "right_wrist_0_rgb": laptop_image,
        }
        image_masks = {
            "base_0_rgb": np.True_,
            "left_wrist_0_rgb": np.True_,
            "right_wrist_0_rgb": np.False_,  # Duplicate for right wrist camera and we disable it
        }

        inputs = {
            "state": state,
            "image": images,
            "image_mask": image_masks,
        }

        if "actions" in data:
            actions = np.asarray(data["actions"])
            inputs["actions"] = transforms.pad_to_dim(actions, self.action_dim)

        if "prompt" in data:
            inputs["prompt"] = data["prompt"]

        return inputs


@dataclasses.dataclass(frozen=True)
class SO101Outputs(transforms.DataTransformFn):
    def __call__(self, data: dict) -> dict:
        actions = np.asarray(data["actions"][:, :6])  # we return the clipped actions as so101 has only 6 joints
        return {"actions": actions}


```

</details>


###### LerobotSO101Config

You need to modify `src/openpi/training/config.py`
<details>
<summary><code>LerobotSO101Config</code> class and <code>TrainConfig</code></summary>

Create a Dataclass config for your robot.

```python3

@dataclasses.dataclass(frozen=True)
class LerobotSO101Config(DataConfigFactory):
    use_delta_joint_actions: bool = True

    default_prompt: str | None = None

    # Repack transforms.
    repack_transforms: tyro.conf.Suppress[_transforms.Group] = dataclasses.field(
        default=_transforms.Group(
            inputs=[
                _transforms.RepackTransform(
                    {
                        "images": {"front": "observation.images.front", "laptop": "observation.images.laptop"},
                        # based on you camera setup. my cameras were named front and laptop
                        "state": "observation.state",
                        "actions": "action",
                    }
                )
            ]
        )
    )
    # Action keys that will be used to read the action sequence from the dataset. In my case actions were from the leader arm.
    action_sequence_keys: Sequence[str] = ("action",)

    @override
    def create(self, assets_dirs: pathlib.Path, model_config: _model.BaseModelConfig) -> DataConfig:
        data_transforms = _transforms.Group(
            inputs=[so101_policy.SO101Inputs(action_dim=model_config.action_dim)],
            outputs=[so101_policy.SO101Outputs()],
        )

        if self.use_delta_joint_actions:
            delta_action_mask = _transforms.make_bool_mask(5, -1) # SO101 has 6 joints, 5 for links and last one for gripper.
            data_transforms = data_transforms.push(
                inputs=[_transforms.DeltaActions(delta_action_mask)],
                outputs=[_transforms.AbsoluteActions(delta_action_mask)],
            )

        model_transforms = ModelTransformFactory(default_prompt=self.default_prompt)(model_config)

        return dataclasses.replace(
            self.create_base_config(assets_dirs),
            repack_transforms=self.repack_transforms,
            data_transforms=data_transforms,
            model_transforms=model_transforms,
            action_sequence_keys=self.action_sequence_keys,
        )
```

After adding the datasclass, we need to add the config for our robot in `_CONFIGS`


```python3

#
# Fine-tuning on SO101 LoRA.
#
TrainConfig(
    name="pi0_so101_lora",
    model=pi0.Pi0Config(paligemma_variant="gemma_2b_lora", action_expert_variant="gemma_300m_lora"),
    data=LerobotSO101Config(
        repo_id="SGPatil/so101_table_cleanup", # repo id of your dataset
        default_prompt="do something",
        repack_transforms=_transforms.Group(
            inputs=[
                _transforms.RepackTransform(
                    {
                        "images": {
                            "front": "observation.images.front",
                            "laptop": "observation.images.laptop",
                        },
                        "state": "observation.state",
                        "actions": "action",
                    }
                )
            ]
        ),
    ),
    weight_loader=weight_loaders.CheckpointWeightLoader("gs://openpi-assets/checkpoints/pi0_base/params"), # Pi0 base model weights
    num_train_steps=10_000,
    batch_size=16, # I kept it at 16, you can change this accordingly 
    freeze_filter=pi0.Pi0Config(
        paligemma_variant="gemma_2b_lora", action_expert_variant="gemma_300m_lora"
    ).get_freeze_filter(),
    ema_decay=0.999,
),
```

</details>

###### Modality.json
For SO101 with a dual cam setup, i made modality.json inside `your_dataset/meta/modality.json`
<details>
<summary>click to expand</summary>


```json
{
    // Modify state and action dims according to your robot.
    "state": {
        "single_arm": {
            "start": 0,
            "end": 5
        },
        "gripper": {
            "start": 5,
            "end": 6
        }
    },
    "action": {
        "single_arm": {
            "start": 0,
            "end": 5
        },
        "gripper": {
            "start": 5,
            "end": 6
        }
    },
    // Map the video keys.
    "video": {
        "front": {
            "original_key": "observation.images.front"
        },
        "laptop": {
            "original_key": "observation.images.laptop"
        }
    },
    "annotation": {
        "human.task_description": {
            "original_key": "task_index"
        }
    }
}
```

</details>

###### So101DualCamDataConfig

<details>
<summary> In case of SO101 GR00T already has a so100 baseclass.</summary>

```python
class So101DualCamDataConfig(So100DataConfig):  # So100DataConfig is already made
                                                # just map the video, state and action keys
    video_keys = ["video.front", "video.laptop"]
    state_keys = ["state.single_arm", "state.gripper"]
    action_keys = ["action.single_arm", "action.gripper"]
    language_keys = ["annotation.human.task_description"]
    observation_indices = [0]
    action_indics = list(range(16))
```
After adding that you have to add your class in `DATA_CONFIG_MAP` at the end.



Even if you have a different robot config, you can look at the various examples and they have a [guide](https://github.com/NVIDIA/Isaac-GR00T/blob/main/getting_started/3_0_new_embodiment_finetuning.md) on github.
</details>