"""Float vs int8: DS2 metrics of each neural network before and after quantization.

Reads only the models already saved by training (nothing is trained or
re-exported, so the .tflite files and the firmware headers stay as they are):
    ml/models/cnn_classifier_resnet.keras        + .tflite
    ml/models/cnn_classifier_mobilenet_v2.keras  + .tflite
    ml/models/cnn_classifier_mobilenet_v3.keras  + .tflite
    ml/models/mlp_classifier.joblib (scikit-learn float) + mlp_classifier.tflite
and evaluates both versions on the 49,668 DS2 beats, on the computer.

    python ml/src/compare_float_int8.py
    python ml/src/compare_float_int8.py --models mlp cnn_mobilenet_v3

Prints the table (Table 5) and, per model, how many beats changed class after
quantization and how many became right or wrong. Saves
ml/results/float_vs_int8.csv. The int8 evaluation runs beat by beat, like the
firmware: a few minutes per CNN.
"""

import argparse
import csv
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

ml_directory = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ml_directory / 'src'))
sys.path.insert(0, str(ml_directory / 'src' / 'classifiers'))
os.chdir(ml_directory)  # the training scripts save the models to the relative path 'models'

from sklearn.metrics import accuracy_score, f1_score, recall_score  # noqa: E402

from helpers import evaluate_tflite, extract_neurokit_features  # noqa: E402
from load_data import build_full_dataset, classes  # noqa: E402

NSV = [classes.index(name) for name in ('N', 'S', 'V')]
NSVF = [classes.index(name) for name in ('N', 'S', 'V', 'F')]
CNNS = {
    'cnn_resnet': ('cnn_classifier_resnet', 'ResNet-1D'),
    'cnn_mobilenet_v2': ('cnn_classifier_mobilenet_v2', 'MobileNetV2-1D'),
    'cnn_mobilenet_v3': ('cnn_classifier_mobilenet_v3', 'MobileNetV3-1D'),
}
ALL_MODELS = list(CNNS) + ['mlp']


def metrics(y_true, y_pred):
    return {
        'acc': accuracy_score(y_true, y_pred),
        'se_nsv': recall_score(y_true, y_pred, labels=NSV, average='macro', zero_division=0),
        'f1_nsv': f1_score(y_true, y_pred, labels=NSV, average='macro', zero_division=0),
        'f1_nsvf': f1_score(y_true, y_pred, labels=NSVF, average='macro', zero_division=0),
        'f1_s': f1_score(y_true, y_pred, labels=[classes.index('S')], average='macro', zero_division=0),
    }


def evaluate_cnn(module_name, test):
    import importlib

    import keras

    module = importlib.import_module(module_name)
    inputs, y = module.prepare_inputs(test)
    model = keras.models.load_model(Path('models') / f'{module_name}.keras')
    float_pred = np.argmax(model.predict(inputs, batch_size=1024, verbose=0), axis=1)
    int8_pred = evaluate_tflite(Path('models') / f'{module_name}.tflite', inputs, y)
    return np.asarray(y).astype(int), np.asarray(float_pred).astype(int), np.asarray(int8_pred).astype(int)


def evaluate_mlp(test):
    import joblib

    saved = joblib.load(Path('models') / 'mlp_classifier.joblib')
    x_test, y = extract_neurokit_features(test.X, test.rr, test.y)
    x_test = saved['scaler'].transform(x_test).astype(np.float32)
    float_pred = saved['model'].predict(x_test)
    int8_pred = evaluate_tflite(Path('models') / 'mlp_classifier.tflite', [x_test], y)
    return np.asarray(y).astype(int), np.asarray(float_pred).astype(int), np.asarray(int8_pred).astype(int)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--models', nargs='+', choices=ALL_MODELS, default=ALL_MODELS)
    arguments = parser.parse_args()

    for model in arguments.models:
        name = CNNS[model][0] if model in CNNS else 'mlp_classifier'
        needed = [f'{name}.keras' if model in CNNS else f'{name}.joblib', f'{name}.tflite']
        missing = [file for file in needed if not (Path('models') / file).exists()]
        if missing:
            sys.exit(f'[ERROR] {model}: missing ml/models/{", ml/models/".join(missing)} '
                     '(run it on the computer where the models were trained)')

    _, _, test = build_full_dataset(SimpleNamespace(split=True, input_size=256, feature='MLII'))
    rows, changes = [], []
    for model in arguments.models:
        print(f'\n[RUN] {model}')
        if model in CNNS:
            y, float_pred, int8_pred = evaluate_cnn(CNNS[model][0], test)
            label = CNNS[model][1]
        else:
            y, float_pred, int8_pred = evaluate_mlp(test)
            label = 'MLP'
        for version, pred in (('float32', float_pred), ('int8', int8_pred)):
            rows.append({'model': label, 'version': version, **metrics(y, pred)})
        changed = int(np.sum(float_pred != int8_pred))
        became_right = int(np.sum((float_pred != y) & (int8_pred == y)))
        became_wrong = int(np.sum((float_pred == y) & (int8_pred != y)))
        changes.append(f'{label:<16}{changed:>6} of {len(y)} beats change class '
                       f'({100 * changed / len(y):.2f}%): {became_right} became right, '
                       f'{became_wrong} became wrong (net {became_right - became_wrong:+d})')

    header = f'{"Model":<16}{"Version":<9}{"Acc":>8}{"Se(NSV)":>9}{"F1(NSV)":>9}{"F1(NSVF)":>10}{"F1 S":>8}'
    print('\n' + header + '\n' + '-' * len(header))
    for row in rows:
        print(f'{row["model"]:<16}{row["version"]:<9}{row["acc"]:>8.4f}{row["se_nsv"]:>9.4f}'
              f'{row["f1_nsv"]:>9.4f}{row["f1_nsvf"]:>10.4f}{row["f1_s"]:>8.4f}')
    print()
    for index in range(0, len(rows), 2):
        float_row, int8_row = rows[index], rows[index + 1]
        print(f'{float_row["model"]:<16}difference int8 - float: '
              f'Acc {100 * (int8_row["acc"] - float_row["acc"]):+.2f} p.p., '
              f'Se macro (N, S, V) {100 * (int8_row["se_nsv"] - float_row["se_nsv"]):+.2f} p.p., '
              f'F1 macro (N, S, V) {int8_row["f1_nsv"] - float_row["f1_nsv"]:+.4f}')
    print()
    for line in changes:
        print(line)

    output = Path('results') / 'float_vs_int8.csv'
    output.parent.mkdir(parents=True, exist_ok=True)
    with open(output, 'w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f'\n[DONE] Saved ml/{output}')


if __name__ == '__main__':
    main()
