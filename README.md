# Securing the IoT: Human Activity Recognition from smartphone sensors

Group Exercises 1 to 7 of Assessment S1 (IoT Portfolio). Exercise 8: <https://canva.link/o42y95htozw3eax>. Kaggle Notebook: <https://www.kaggle.com/code/johnsmithjs/assessment-1-securing-the-iot>.

| | |
|---|---|
| **Public dataset** | MotionSense, `raw_data/public_data.zip` (24 subjects, iPhone 6s in front trouser pocket, 50 Hz). <https://github.com/mmalekzadeh/motion-sense> |
| **App** | Sensor Logger (iOS and Android), CSV export |
| **Group data** | 4 members (M1 to M4), 5 activities, about 60 s each, 20 recordings in total (`raw_data/private_data.zip`). All members held their phone in the hand. |
| **Activities** | walking, jogging, walking upstairs, walking downstairs, laying down |

---

## How to run (for the marker)

Python 3.12 on Windows was used, with these package versions:

| Package | Version |
|---|---|
| numpy | 2.5.5 |
| pandas | 3.1.2 |
| scikit-learn | 1.10.0 |
| matplotlib | 3.11.2 |
| joblib | 1.6.0 |
| tensorflow | 2.22.0 |

From this folder, run each command in turn:

```powershell
python -m pip install numpy==2.5.5 pandas==3.1.2 scikit-learn==1.10.0 matplotlib==3.11.2 joblib==1.6.0 tensorflow==2.22.0
python machinelearning.py   # Ex 5 and 6 (machine learning), about 1 min
python deeplearning.py      # Ex 7 (deep learning), about 10 min on CPU
```

| File | Contents |
|---|---|
| `machinelearning.py` | Exercises 5 and 6: Random Forest |
| `deeplearning.py` | Exercise 7: CNN and RNN (LSTM), plus the comparison with the Random Forest |
| `normalized_data/public_data_normalized.zip` | MotionSense, cleaned and normalised (Exercise 4). Column `split` marks train/test subjects. |
| `normalized_data/private_data_normalized.zip` | Our Sensor Logger data, cleaned, anonymised and normalised (Exercise 4) |
| `raw_data/public_data.zip`, `raw_data/private_data.zip` | The original raw data, before cleaning and normalisation. In `private_data`, each member has a folder of recordings named `<Activity>_<Name>-<date>_<time>`. |
| `results/` | Created by the scripts: confusion matrices, trained models, `rf_results.json`, `dl_results.json`, training curves, `model_comparison.png` |

Each zip holds one CSV (`PublicMotionSenseDataset.csv` and `GroupPrivateDataset.csv`). The public CSV is 137 MB, so it's zipped (38 MB) to fit GitHub's 100 MB file limit, and the group CSV is zipped the same way for consistency. The scripts read the zips directly, so there's no need to unzip them.

Both scripts read the already-normalised data, so no preprocessing code needs to be run.

---

## Exercise 1: Dataset and activities

We chose **MotionSense** (Malekzadeh et al., 2019). It was recorded with an iPhone's CoreMotion "device motion" API, the same sensor stack Sensor Logger reads on iOS, so the channels line up: user acceleration, gravity, rotation rate and attitude.

MotionSense has six activities: downstairs, upstairs, walking, jogging, sitting and standing. It has no *laying* class. Sitting, standing and laying are all stationary postures, so we merged them into one **Stationary** class. That leaves five shared classes: `downstairs, upstairs, walking, jogging, Stationary`.

## Exercise 2: App

We used **Sensor Logger**. It records the accelerometer, gravity, gyroscope and orientation at about 100 Hz (62.5 Hz on one of the Android phones), and exports each sensor as a CSV file.

## Exercise 3: Data collection

Each member recorded about one minute of each activity while holding their phone in their hand. That gives 20 recordings from four phones: two iPhones (M1, M2) and two Samsung Androids (M3, M4).

**Security observation.** Besides the sensors we asked for, the export also contains a persistent device ID, the phone model, the OS version, the timezone, and `Activity.csv`. That last file holds the phone operating system's own activity classification ("walking", "running", "stationary"). In other words, the OS is already doing HAR on the user without being asked. Our cleaned dataset keeps none of these identifiers.

---

## Exercise 4: Clean-up and normalisation

This was done once, as a data-preparation step, and the results are saved in `normalized_data/`. The two model scripts start from these files. The z-score means and standard deviations are written at the top of both scripts. They are needed only to convert back to physical units, for the orientation-free features and the rotation augmentation.

| Step | What we did and why |
|---|---|
| Load | 360 MotionSense CSVs (1,412,865 rows). For our data, `Accelerometer.csv` (user acceleration, gravity removed), `Gravity.csv` and `Gyroscope.csv` from each recording. |
| Harmonise units | Sensor Logger reports m/s². We divided by 9.80665 to get g, the unit MotionSense uses. Rotation rate is rad/s in both. |
| Harmonise axes | Android reports +1 g at rest, while iOS/CoreMotion reports −1 g. We negated the Android accelerometer and gravity values. **Check:** mean \|gravity\| is 1.000 g in both datasets. |
| Anonymise | Device ID, model and timezone removed. Members renamed M1 to M4. |
| Missing values and duplicates | Rows sorted by timestamp, duplicate timestamps dropped, NaN/inf rows removed (none found). |
| Trim | The first and last 3 s of each recording removed, since that is when the user taps start and stop. |
| Filter and resample | 4th-order Butterworth low-pass at 20 Hz to prevent aliasing, then linear interpolation to a common **50 Hz** grid. This also aligns the accelerometer, gravity and gyroscope timestamps, which differ on Android. |
| Outliers | Values clipped to the sensors' full-scale range (±8 g, ±35 rad/s). Only 1 public value was affected. |
| Labels | Sitting, standing (MotionSense) and laying (ours) all relabelled **Stationary** |
| **Normalisation** | z-score per channel, **fitted only on the public training subjects**, then applied unchanged to the public test set and to our data. Fitting on all the data would leak information from the test sets. |
| Windowing (in the scripts) | 2.56 s windows (128 samples) with 50% overlap: 21,539 public windows and 846 group windows |

After normalisation the public training data has mean 0 and std 1 on every channel. Our data does not: `gravity.y` has mean −2.8 (σ units) and `gravity.z` has mean −0.7. That is the first sign of a **domain shift**.

| Mean gravity direction (g) | x | y | z | What it means |
|---|---|---|---|---|
| MotionSense (all activities) | 0.04 | **0.87** | −0.1 | Phone upright in a trouser pocket |
| Group, e.g. M2 walking | 0.10 | −0.40 | **−0.90** | Phone held in the hand, roughly flat |

Hand-held phones also move less than phones in a pocket. M2's walking has an acceleration-magnitude std of 0.085 g, against 0.47 g in MotionSense.

---

## Exercise 5: Random Forest

`machinelearning.py`

* **Features:** 10 statistics per signal: mean, std, min, max, median, IQR, energy, mean absolute difference, dominant frequency, and spectral energy in the 3–10 Hz band. They are computed for 13 signals, giving 130 features per window:
  * the 9 normalised axis channels
  * 4 orientation-free signals that do not depend on how the phone is held: |user acceleration|, vertical acceleration (projected onto gravity), horizontal acceleration and |rotation rate|
* **Model:** `RandomForestClassifier(n_estimators=300, min_samples_leaf=2, class_weight="balanced")`
* **Split:** by subject. 19 subjects train the model and subjects 3, 8, 13, 18 and 23 are kept unseen for testing. A random split would put windows from the same person in both sets and inflate the score.
* **5-fold GroupKFold CV** on the training subjects: **92.4% ± 2.1**.

## Exercise 6: Does the model work?

**a) Unseen public subjects:** **89.5%** accuracy (macro-F1 0.86). Jogging and Stationary are close to perfect. Most errors are walking predicted as stairs.

**b) Our own Sensor Logger data:** accuracy falls to **52.6%**. Jogging and Stationary still transfer well, but walking, upstairs and downstairs get mixed up. These three are separated by subtle gait differences, and those depend heavily on where the phone is carried.

**c) Exploring further (leave-one-member-out):** we added three members' recordings to the training data and tested on the fourth, repeating this for each member. Accuracy rose to **64.8%** (macro-F1 0.65). Even a few minutes of data from other hand-held phones recovers a large part of the gap.

## Exercise 7: Deep learning (CNN and RNN)

`deeplearning.py`

These networks take the raw normalised windows (128 × 9) as input, with no hand-crafted features, and use the same subject split as the Random Forest. Subjects 1, 10 and 20 are held out for early stopping.

* **CNN_1D:** 3 Conv1D blocks (64-64-128 filters, BatchNorm, ReLU), global average pooling, dropout, dense softmax.
* **RNN_LSTM:** 2 stacked LSTM(64) layers with dropout, then dense softmax.
* **CNN_1D_rotation_aug:** the same CNN, but every training window is randomly rotated in 3D (the same rotation for acceleration, gravity and gyroscope). This simulates a phone carried in any orientation, which directly targets the domain shift found in Exercise 4.

### Results (all models)

| Model | Public test acc | Public test macro-F1 | Group data acc | Group data macro-F1 | M1 | M2 | M3 | M4 |
|---|---|---|---|---|---|---|---|---|
| Random Forest | 0.895 | 0.862 | 0.526 | 0.499 | 0.635 | 0.371 | 0.495 | 0.605 |
| CNN_1D | 0.973 | 0.958 | 0.446 | 0.368 | 0.536 | 0.291 | 0.458 | 0.500 |
| RNN_LSTM | 0.915 | 0.881 | 0.297 | 0.297 | 0.479 | 0.056 | 0.382 | 0.271 |
| CNN_1D_rotation_aug | **0.974** | **0.961** | 0.591 | 0.569 | 0.592 | 0.535 | 0.703 | 0.533 |
| Random Forest + group data | – | – | **0.648** | **0.645** | 0.678 | 0.601 | 0.759 | 0.552 |

![comparison](results/model_comparison.png)

### Findings

1. **Deep learning is applicable and better on data like its training data.** The CNN scores 97.3% on unseen MotionSense subjects, against 89.5% for the Random Forest, without any feature engineering. The LSTM (91.5%) is slightly better than the RF but trains more slowly.
2. **Plain deep models generalise worst to new devices.** The CNN drops to 45% and the LSTM to 30% on our phones. They learned the exact signal shapes of an iPhone 6s in a trouser pocket. The LSTM gets only 5.6% of M2's hand-held windows right.
3. **Building in invariance helps.** Rotation augmentation raises the CNN from 45% to **59%** on our data at no cost on public data (97.4%).
4. **Data from the target devices helps most.** Adding the other members' recordings brings the RF to **65%**, the best result on our data. Most of the remaining confusion is among walking, upstairs and downstairs. Stationary and jogging are recognised reliably.
5. **Laying vs sitting/standing:** Stationary was recognised well even though MotionSense contains no laying data. Motion intensity alone separates "still" from "moving".

### Limitations

* Only about 1 minute per activity per member, which gives 846 windows. Per-member accuracies are therefore noisy (±5–10 points).
* Our phones were all hand-held, while MotionSense used the front trouser pocket. How each person held their phone (flat, upright, swinging) was not controlled.
* Running and jogging were recorded as one activity, and laying was mapped to the merged Stationary class.
* No hyper-parameter search was done. All results come from one seeded run (seed 42).

### Security and privacy relevance (for Exercise 8)

From about 5 minutes of anonymous motion data per person, with no GPS and no names, a model trained only on strangers' public data identifies what someone is doing with 53–59% accuracy. With a little labelled data from other people's hand-held phones, that rises to 65%. Stationary versus moving, and jogging, are detected reliably either way. Any app with motion-sensor permission can do this, and on both iOS and Android that permission needs no runtime prompt. The phone OS was also already labelling our activities on its own (`Activity.csv`).

---

## References

* Malekzadeh, M., Clegg, R.G., Cavallaro, A. and Haddadi, H. (2019) 'Mobile sensor data anonymization', *Proceedings of the International Conference on Internet of Things Design and Implementation (IoTDI '19)*, pp. 49–58. doi:10.1145/3302505.3310068. Dataset: <https://github.com/mmalekzadeh/motion-sense>
* Choi, T.H. (n.d.) *Sensor Logger* (version 1.71) [mobile app]. Available at: <https://www.tszheichoi.com/sensorlogger>
* Pedregosa, F. et al. (2011) 'Scikit-learn: machine learning in Python', *Journal of Machine Learning Research*, 12, pp. 2825–2830.
* Abadi, M. et al. (2016) 'TensorFlow: a system for large-scale machine learning', *12th USENIX Symposium on Operating Systems Design and Implementation (OSDI '16)*, pp. 265–283.
* Breiman, L. (2001) 'Random forests', *Machine Learning*, 45(1), pp. 5–32.

**AI acknowledgement (required by the brief):** the code and this write-up were drafted with the help of Claude (Anthropic, <https://claude.ai>). The group must review, critically evaluate and modify them before submission.