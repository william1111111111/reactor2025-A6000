"""Select one epoch by full VAL FRC, keeping the calibration fixed."""
import numpy as np
from experiment import digest, save, setup
from predict import fw, predict, settings
from evaluate import all_session_targets
from fast_frc import candidate_frc

if __name__ == '__main__':
    args, processor = setup('val')
    params = settings(args.config)
    split = args.data / 'val'
    paths = fw.sources(split)
    assert len(paths) == 1142
    weights = [args.weights / f'epoch{i}.pt' for i in range(1, 5)]
    students = [fw.load_student(w, device='cuda') for w in weights]
    scores = []
    for path in paths:
        x = fw.read_inputs(split, path)
        preds = [predict(student, x, params) for student in students]
        y = all_session_targets(split, path.with_suffix(''), preds[0], processor)
        scores.append([candidate_frc(y.numpy(), p.numpy()).sum() for p in preds])
    means = np.mean(scores, axis=0)
    assert np.isfinite(means).all()
    best = int(means.argmax())
    save(args.output, dict(epoch=best+1, frc=means.tolist(), weight_sha=digest(weights[best]),
                           frozen_sha=digest(args.config)))
