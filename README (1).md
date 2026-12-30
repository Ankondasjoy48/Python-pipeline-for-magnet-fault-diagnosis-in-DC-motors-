# Magnet Fault Diagnosis in Electric Motors, with Leakage and Confound Checks

A Python pipeline that tests whether magnet faults in small DC motors can be detected from **smartphone audio** and from **motor current and speed features**. It also tests whether a good score really comes from the magnet, or only from the way the data was recorded or split.

The second question is the main point of the project. With only 20 audio recordings, a classifier can reach a high score by recognising the room or the phone position instead of the fault. The pipeline runs checks for this before it reports any accuracy.

## What it does

1. **Finds and audits the data** under the folder you give it.
2. **Extracts audio features** from 0.8 s windows, using the estimated shaft speed.
3. **Looks for recording sessions** from timestamps, and checks whether session and fault label are the same thing.
4. **Runs confound probes**: can the label be predicted from the quietest windows, or from each third of the frequency range alone?
5. **Classifies debonded and re-bonded motors**, keeping all windows of one recording on the same side of each split.
6. **Runs one-class detection**, trained only on the re-bonded recordings.
7. **Classifies four BLDC motor conditions** under three ways of splitting the data.
8. **Tests transfer** from the electrical data to the audio data, with and without CORAL alignment.
9. **Writes a report** and tables in CSV and LaTeX.

The audio classification, one-class and transfer results each come with a permutation test. The main audio table also has 95 % bootstrap confidence intervals.

## Data

The datasets are not included here. Download them from their original pages:

| Dataset | Content | Source |
| --- | --- | --- |
| Smartphone acoustic dataset for magnet debonding (Zhilevski et al.) | 20 recordings of one brushed DC motor: magnet debonded or re-bonded, 5 speeds, 2 directions | [Mendeley Data, 10.17632/bxcnxfm94c.4](https://doi.org/10.17632/bxcnxfm94c.4) |
| DUDU-BLDC v1 (Baranowski et al.) | 184 rows of current and speed features, 46 in each of 4 classes | [Zenodo, 10.5281/zenodo.15522163](https://doi.org/10.5281/zenodo.15522163) |

Both are published under CC BY 4.0, so cite them if you use them.

In the audio data, "healthy" means the same motor after its magnet was glued back, not a motor that was never damaged.

Put both datasets under one folder. The script searches it for `metadata.csv` and `motors.csv`. Keep the original folder structure of the audio dataset, because audio paths are read relative to it:

```text
data/
├── acoustic/
│   ├── MetadataFiles/metadata.csv
│   ├── TrimmedWav/
│   ├── MobilePhoneRecordings/
│   └── VibrationMeasurementTables/
└── dudu/
    ├── motors.csv
    ├── healthy.csv
    └── faulty.csv
```

The vibration tables are used only for their timestamps. `healthy.csv` and `faulty.csv` are used to recover the experiment IDs that `motors.csv` does not have.

## Installation

```bash
pip install numpy pandas scipy scikit-learn matplotlib xlrd
```

Optional packages:

| Package | Needed for |
| --- | --- |
| `soundfile` or `librosa` | Audio that is not in WAV format |
| `torch` | Autoencoder and random-convolution features, and Deep CORAL. Without it, PCA replaces the autoencoder and the other two are skipped |

## Usage

Check that the data is found:

```bash
python magnet_fault_pipeline.py --stage audit --root "path/to/data"
```

Do a quick trial run, then the full run:

```bash
python magnet_fault_pipeline.py --stage all --root "path/to/data" --n_permutations 10 --out_dir trial
python magnet_fault_pipeline.py --stage all --root "path/to/data" --out_dir results
```

The full run uses 200 permutations and retrains the models for most of them, so it takes much longer than the trial.

| Option | Default | Meaning |
| --- | --- | --- |
| `--stage` | `all` | `audit`, `features`, `sessions`, `confound`, `supervised`, `oneclass`, `dudu`, `transfer` or `all` |
| `--root` | none | Folder that contains both datasets |
| `--out_dir` | `./v8_out` | Output folder |
| `--recording_norm` | off | Normalise features within each recording, which removes fixed offsets such as microphone level |
| `--n_permutations` | 200 | Number of label shuffles in each permutation test |
| `--n_folds` | 5 | Cross-validation folds |
| `--session_gap_min` | 30 | Gap in minutes that starts a new recording session |
| `--window_sec`, `--hop_sec` | 0.8, 0.4 | Audio window length and step |
| `--no_cache` | off | Extract the features again |

Features are cached in the output folder. If you change the window settings or the data, add `--no_cache`, or the old features will be used without a warning.

Run `python magnet_fault_pipeline.py --help` for all options.

## Audio features compared

| Name | Description |
| --- | --- |
| `stats13` | 13 basic time and frequency statistics, also available in the electrical data |
| `order_bands` | Spectrum energy on an axis scaled by shaft speed |
| `envelope` | Envelope spectrum of the most impulsive frequency band, with sidebands around the commutation frequency |
| `logmel` | Mean and spread of 64 log-mel bands |
| `deep_emb` | 16-value embedding learned without labels (autoencoder or PCA) |
| `conv_random` | Features from a convolutional network with random weights. This is a baseline, not a pretrained model |

## Outputs

| File | Content |
| --- | --- |
| `REPORT.md` | All results, with the confound verdict first |
| `metrics.json` | The same results in machine-readable form |
| `data_audit.txt`, `sessions.csv`, `acoustic_frontend.csv` | What was found, inferred sessions, and speed estimates |
| `probe_quiet_windows.json`, `probe_out_of_band.json` | Confound probes |
| `supervised_benchmark.csv`, `oneclass_scores.csv` | Audio results |
| `dudu_results.csv`, `transfer_results.json` | Electrical and transfer results |
| `features_acoustic.csv`, `features_dudu.csv` | Cached features |
| `paper_tables/` | Tables as CSV and LaTeX, a methods paragraph, a results digest and a run manifest |

## How to read the results

- **Start with the verdict and the session check.** If each session contains only one motor condition, the audio data cannot separate the magnet from the recording environment.
- **Look at the permutation p-value, not only the accuracy.** There are 20 independent recordings, however many windows are cut from them.
- **"No confound detected" is not proof that there is none.** It also appears when every classifier is at chance level.
- **For the electrical data, use the `block_split` result.** It trains on the first half of each class and tests on the second half. A random split puts related rows on both sides and gives a higher score.

### Findings from earlier versions

These numbers are recorded in the notes at the top of the script. They come from earlier versions of the pipeline, not from the current one:

- Log-mel features classified all 20 recordings correctly (permutation p = 0.005), while the physics-based envelope features reached only 0.600. A real mechanical signature should favour the envelope features, so this pattern suggests a recording-environment confound.
- Accuracy on the four DUDU-BLDC classes fell from 0.957 with a random split to 0.630 with a block split.

For this reason, the project does not claim that magnet debonding can be detected from this audio dataset. Settling the question would need new recordings, with both motor conditions alternated within each session.

## Known limitations

- The audio comes from one motor, with one recording for each combination of condition, speed and direction.
- The session-level permutation test, used when a session contains both conditions, gives each session the label of its first recording. That test is not reliable yet: it can return `n/a`, and any p-value marked with the unit `session` should not be reported.
- `motors.csv` is required for automatic discovery. Without it, pass `--motors_csv path/to/healthy.csv`. The script then combines `healthy.csv` and `faulty.csv`, which gives two classes instead of four.
- One-class detection returns `n/a` when there are fewer healthy windows than features.
- Deep CORAL sees the unlabelled audio features during training. State this if you report its result.

## References

- Zhilevski, M., Yordanov, N., Ertarğın, M., Mikhov, M., Günay, M. (2026). *A Smartphone-Based Acoustic Dataset for Permanent Magnet Debonding Diagnosis in Brushed DC Motors*, version 4. Mendeley Data. https://doi.org/10.17632/bxcnxfm94c.4
- Baranowski, J., Bauer, W., Jarzyna, K., Piątek, P. (2025). *DUDU-BLDC: Dataset for Diagnostics of Brushless DC Motors with Degrading Magnets*. Zenodo. https://doi.org/10.5281/zenodo.15522163
