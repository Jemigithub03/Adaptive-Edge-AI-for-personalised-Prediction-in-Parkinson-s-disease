# Adaptive Edge AI for Personalised Prediction in Parkinson's Disease

This is my M.Tech dissertation project at Amrita Vishwa Vidyapeetham (Amritapuri Campus), under Dr. Sangeeth Kumar. It uses wearable gait sensors to tell people with Parkinson's disease (PD) apart from healthy controls. The model is small enough to run on a wearable or edge device.

This is research code. It is not a medical tool and must not be used to diagnose anyone.

## The problem

Most gait systems for Parkinson's use many sensors and large deep learning models. That makes them uncomfortable to wear and hard to run on small devices. I wanted to find out three things:

1. How few sensors are enough?
2. Can a small model run on an edge device with less than 500 MB of RAM?
3. Can we explain which sensors drive each prediction?

## Data

I used the public WearGait-PD dataset (Synapse ID `syn52540892`). It has walking recordings from 13 body-worn IMU sensors (accelerometer and gyroscope) at 100 Hz, from people with PD and age-matched controls.

- Main tasks: SelfPace and HurriedPace walking
- Extra tasks: TUG and Tandem Gait
- After preprocessing: 12,997 walking windows from 181 subjects (98 with PD)

The data is not in this repository. You need a free Synapse account and must follow the dataset's terms of use.

## Method

1. Preprocessing: a 20 Hz low-pass Butterworth filter, 2 second windows with 50% overlap (walking only), and z-score scaling fitted on training data only.
2. Model: a small Temporal Convolutional Network (TCN) with 4 blocks, kernel size 3 and dilations 1, 2, 4, 8.
3. Validation: 5-fold cross-validation by subject. Each person is either in training or in testing, never both, so the results are for people the model has not seen.
4. Sensor selection: three ranking methods plus nested forward selection, so the choice does not leak test data.
5. Edge test: a NumPy version of the model, measured on 1 CPU thread with a 500 MB memory limit.
6. Explainability: SHAP on the TCN, checked against a Random Forest.

## Results

All numbers are subject-level and cross-validated.

| Model | Sensors | Parameters | AUC |
|-------|---------|-----------|-----|
| Full TCN | 13 | 10,546 | 0.710 |
| Reduced TCN (selection inside the folds) | about 2 | | 0.680 |
| Reduced TCN (2 shank sensors, final) | 2 | 6,322 | 0.740* |

\*This number is optimistic, because the shank sensors were chosen using all subjects. The honest estimate is 0.680.

- The two lateral shank sensors (left and right lower leg) were the most consistent choice. The reduced model could not be proven as good as the full one (difference -0.029, 95% CI -0.112 to +0.058).
- Edge: the NumPy model uses about 44 MB of memory and takes about 2.8 ms per window. The PyTorch version used about 516 MB, so it went over the 500 MB limit.
- SHAP: the left shank carries about 59% of the importance and the right shank about 41%. This order changed between folds, so please don't read too much into it.
- Personalisation: methods that need no labels gave no gain (accuracy 0.647 to 0.648). Using a few labelled windows gave about 0.99 accuracy, but a control with wrong labels scored almost the same, so that gain is memorisation. The final model is one generalised TCN.

## Limitations

- The dataset is small, so the confidence intervals are wide and the folds vary a lot.
- The PD and control groups differ in age, so age may affect the results as well as the disease.
- Sensor selection changed between folds. Only the shank sensors stayed consistent.

## Files

- `weargait_v2.ipynb`: the full pipeline, from download to final model (written for Google Colab)
- `Project_ppt.pptx`: the presentation with all tables and figures

## How to run

1. Open `weargait_v2.ipynb` in Google Colab.
2. Make a Synapse account, create a personal access token, and request access to the dataset.
3. In Colab, open the Secrets panel (key icon), add a secret named `SYNAPSE_TOKEN` with your token, and turn on notebook access. Never paste the token into a cell.
4. Run the cells from top to bottom. The first cells download the data into your Google Drive, so this takes a while and may need a re-run if Colab disconnects.

The notebook installs `synapseclient`, `shap` and `psutil`. It also uses `torch`, `numpy`, `pandas`, `scipy`, `scikit-learn`, `matplotlib` and `ipywidgets`, which Colab already has.

## Author

Jemima James J, M.Tech in Biomedical Engineering and Artificial Intelligence
Amrita Center for Wireless Networks and Applications, Amrita Vishwa Vidyapeetham
GitHub: [Jemigithub03](https://github.com/Jemigithub03)

## Reference

Anderson et al., "WearGait-PD: An open-access wearables dataset for gait in Parkinson's disease and age-matched controls," medRxiv, 2024. https://doi.org/10.1101/2024.09.11.24313476
