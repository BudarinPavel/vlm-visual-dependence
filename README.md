## Visual CounterFact dataset setup

The project supports two modes for loading `mgolov/Visual-Counterfact`:

1. **Online mode**  
   If the environment can access Hugging Face Hub, the dataset loader will download the requested split automatically.

2. **Restricted / offline mode**  
   If Hugging Face access is limited or unstable, prepare the dataset on another machine and upload it locally.

### Offline preparation

For the initial experiments we use the `color` split only.

Run this on a machine with internet access:

```bash
python3 - <<'PY'
from datasets import load_dataset

ds = load_dataset("mgolov/Visual-Counterfact", split="color")
ds.save_to_disk("visual_counterfact_color")
print(ds)
PY```

Then archive it: `zip -r visual_counterfact_color.zip visual_counterfact_color`

Upload the archive into: `data/raw/`

and unpack it so the final path is: `data/raw/visual_counterfact_color`
