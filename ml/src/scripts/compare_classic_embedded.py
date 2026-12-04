"""Random Forest and SVM: DS2 metrics of the scikit-learn model (computer)
against the version converted to C and run on the boards.

Answers "did the conversion to C (emlearn / int16 SVM) cost accuracy?":
    - computer: the saved scikit-learn models, unchanged
          ml/models/random_forest_classifier.pickle
          ml/models/svm_classifier.joblib
      evaluated on the 49,668 DS2 beats with the Python features;
    - boards: the per-beat predictions benchmark_serial.py already saved
          <mcu>_firmware/results/inference/<model>_serial.csv
      (or <mcu>_firmware/results/ for older runs).

Nothing is trained, exported or sent to a board.

    python ml/src/compare_classic_embedded.py
    python ml/src/compare_classic_embedded.py --models rf

Prints a table plus, per board, how many beats changed class, and saves
ml/results/classic_pc_vs_embedded.csv.
"""

import argparse
import csv
import os
import pickle
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

ml_directory = Path(__file__).resolve().parents[2]
repository_directory = ml_directory.parent
sys.path.insert(0, str(ml_directory / 'src'))
os.chdir(ml_directory)  # the training scripts save the models to the relative path 'models'

from sklearn.metrics import accuracy_score, f1_score, recall_score  # noqa: E402

from helpers import extract_neurokit_features  # noqa: E402
from load_data import build_full_dataset, classes  # noqa: E402

NSV = [classes.index(name) for name in ('N', 'S', 'V')]
NSVF = [classes.index(name) for name in ('N', 'S', 'V', 'F')]
MODELS = {'rf': 'Random Forest', 'svm': 'SVM'}
BOARDS = {'esp32': 'ESP32-S3', 'stm32': 'STM32'}
SAVED = {'rf': 'random_forest_classifier.pickle', 'svm': 'svm_classifier.joblib'}


def metrics(y_true, y_pred):
    return {
        'acc': accuracy_score(y_true, y_pred),
        'se_nsv': recall_score(y_true, y_pred, labels=NSV, average='macro', zero_division=0),
        'f1_nsv': f1_score(y_true, y_pred, labels=NSV, average='macro', zero_division=0),
        'f1_nsvf': f1_score(y_true, y_pred, labels=NSVF, average='macro', zero_division=0),
        'f1_s': f1_score(y_true, y_pred, labels=[classes.index('S')], average='macro', zero_division=0),
    }


def load_computer_model(model):
    if model == 'rf':
        with open(Path('models') / SAVED['rf'], 'rb') as handle:
            return pickle.load(handle)['model']
    import joblib
    return joblib.load(Path('models') / SAVED['svm'])  # StandardScaler + SVC pipeline


def class_index(value):
    value = value.strip()
    return classes.index(value) if value in classes else int(float(value))


def board_predictions(board, model, count):
    """Predictions saved by benchmark_serial.py, placed by beat_index; None if
    that board has no complete run of the model."""
    for folder in ('results/inference', 'results'):
        path = repository_directory / f'{board}_firmware' / folder / f'{model}_serial.csv'
        if path.exists():
            break
    else:
        print(f'[SKIP] {BOARDS[board]}: no {model}_serial.csv')
        return None
    predictions = np.full(count, -1, dtype=int)
    with open(path, newline='', encoding='utf-8') as handle:
        for row in csv.DictReader(handle):
            predictions[int(row['beat_index'])] = class_index(row['predicted_class'])
    missing = int(np.sum(predictions < 0))
    if missing:
        print(f'[SKIP] {BOARDS[board]}: {path.name} has {missing} beats missing (incomplete run)')
        return None
    return predictions


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--models', nargs='+', choices=list(MODELS), default=list(MODELS))
    arguments = parser.parse_args()

    for model in arguments.models:
        if not (Path('models') / SAVED[model]).exists():
            sys.exit(f'[ERROR] missing ml/models/{SAVED[model]} '
                     '(run it on the computer where the models were trained)')

    _, _, test = build_full_dataset(SimpleNamespace(split=True, input_size=256, feature='MLII'))
    x_test, y_test = extract_neurokit_features(test.X, test.rr, test.y)
    y_test = np.asarray(y_test).astype(int)

    rows, changes = [], []
    for model in arguments.models:
        print(f'\n[RUN] {MODELS[model]}')
        computer = np.asarray(load_computer_model(model).predict(x_test)).astype(int)
        rows.append({'model': MODELS[model], 'version': 'computador (scikit-learn)',
                     **metrics(y_test, computer)})
        for board in BOARDS:
            embedded = board_predictions(board, model, len(y_test))
            if embedded is None:
                continue
            rows.append({'model': MODELS[model], 'version': f'embarcado ({BOARDS[board]})',
                         **metrics(y_test, embedded)})
            changed = int(np.sum(embedded != computer))
            changes.append(f'{MODELS[model]} on {BOARDS[board]}: {changed} of {len(y_test)} beats '
                           f'({100 * changed / len(y_test):.3f}%) differ from the computer')

    header = (f'{"Model":<15}{"Version":<28}{"Acc":>8}{"Se(NSV)":>9}{"F1(NSV)":>9}'
              f'{"F1(NSVF)":>10}{"F1 S":>8}')
    print('\n' + header + '\n' + '-' * len(header))
    for row in rows:
        print(f'{row["model"]:<15}{row["version"]:<28}{row["acc"]:>8.4f}{row["se_nsv"]:>9.4f}'
              f'{row["f1_nsv"]:>9.4f}{row["f1_nsvf"]:>10.4f}{row["f1_s"]:>8.4f}')
    print()
    for line in changes:
        print(line)

    output = Path('results') / 'classic_pc_vs_embedded.csv'
    output.parent.mkdir(parents=True, exist_ok=True)
    with open(output, 'w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f'\n[DONE] Saved ml/{output}')


if __name__ == '__main__':
    main()
