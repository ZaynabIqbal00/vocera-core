# Vocera: speaker verification and anti-spoofing for banking authentication
Research prototype from my final-year project, Bahria University, Islamabad.

## What is in this repo
- `models/`: anti-spoofing training notebook (ASVspoof 2019 LA) and speaker comparison code
- `eval/`: speaker-verification evaluation scripts, EER curves and results (`v2_results.csv`)
- `api/`: FastAPI service combining speaker verification and anti-spoofing

## Speaker verification (ECAPA-TDNN vs CAM++)
Own dataset: 15 speakers, short banking phrases, recorded with consent (not released).
1,285 genuine pairs and 18,615 imposter pairs.

| Condition | ECAPA-TDNN EER | CAM++ EER |
|---|---|---|
| Single clip | 15.6% | 13.8% |
| Enrolled with 5 clips | 9.5% | 8.1% |
| Imposter says the same phrase | 21.2% | 17.0% |

## Anti-spoofing
Lightweight CNN trained on ASVspoof 2019 LA (not the original AASIST).
Evaluation on the official ASVspoof 2019 LA eval set is in progress.

## Limitations
Small speaker set, short clips, one recording setup. Model weights and audio are not included, so the API cannot run without your own weights.
