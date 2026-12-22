# Dataset download workflow

Download the Kaggle [Handwriting Recognition](https://www.kaggle.com/datasets/landlord/handwriting-recognition/data) dataset (`landlord/handwriting-recognition`) into `experiments/data/raw/landlord/` with `scripts/download_dataset.sh`.

## Prerequisites

- Kaggle API credentials: place `kaggle.json` in `~/.kaggle/kaggle.json` and restrict it with `chmod 600 ~/.kaggle/kaggle.json`. Never commit this file.
- `curl` and `unzip` on the `PATH`.

## Steps

1. Run the script from inside `scripts/`: it downloads the zip to the current folder but writes into `../experiments/data/raw/landlord/`.

   ```bash
   cd scripts && bash download_dataset.sh
   ```

2. The script then:
   1. Downloads `handwriting-data.zip` from `https://www.kaggle.com/api/v1/datasets/download/landlord/handwriting-recognition` (`curl -L` to follow redirects).
   2. Unzips it into `experiments/data/raw/landlord/` and deletes the zip.
   3. Moves the image folders `test_v2/test`, `train_v2/train`, `validation_v2/validation` into `test/images/`, `train/images/`, `validation/images/`, and removes the `*_v2` folders.
   4. Renames `written_name_{test,train,validation}_v2.csv` to `{test,train,validation}/label.csv`.
3. Check the result matches `experiments/data/raw/landlord/{test,train,validation}/{images/,label.csv}`. `experiments/data/raw/landlord` is git-ignored.

## Alternatives and troubleshooting

- **Own dataset**: you can prepare your own dataset and place it inside `experiments/data/` instead.
- **Authentication errors**: use the Kaggle CLI instead: `kaggle datasets download landlord/handwriting-recognition -p ../`, then do the unzip and reorganize steps by hand.

> The previous README said to run `chmod 600 ./scripts/download_dataset.sh`; that mode removes execute permission and seems to be a mix-up with the `kaggle.json` step. Running the script through `bash` as above avoids the question; see `TODO.md`.
