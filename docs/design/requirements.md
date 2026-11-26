# Requirements

The goal is to create a pipline that allows me to do live translation speech to speech in real acoustic environement 

## Primary use case

One way translation: 
- User have headphones.  
- User select the language to which the pipline should translate. 
- The pipeline should be able to detect the language of the person speaking in front of the user.

Think upgrading my current airpod pro 2 with an airprod pro 3 translation feature.

## Non-goals

two ways translation : bardge in and turn taking 


## Service level objectives

| Indicator | Definition (from which timestamp to which) | Target | Measured |
| --- | --- | --- | --- |

| Time to first translated audio | end of speech first played chunk | arround 1,5s |  |
| Steady-state lag, p50 / p95 | 1,5s | 2,4s  | |
| Translation quality vs offline | | | | --> I need to look. for Translation KPI to be able to respond to this.
| Concurrent sessions per GPU | | | | --> For now one session but we can work on this after. 
| Session setup time | | | | --> 300ms with model loading 

## Latency budget

Split the lag target across stages before measuring, then compare.

| Stage | Budget | Measured | Notes |
| --- | --- | --- | --- |
| Capture and network in | 100 ms  |  TBD |  Audio capture, encoding resmapling if needed and upload |
| VAD / segmentation | 300 ms  | TBD | Speech endpoint detection and segmentation |
| ASR | 250 ms | TBD | Final transcription of the audio segement |
| Policy wait | 200ms | TBD | wait for sufficient linguistic context |
| Translation | 150ms  | TBD  | source to target text translation |
| TTS first chunk | 350ms | TBD| Time to generate the first playable audio chunk |
| Network out and jitter buffer | 150 ms| TBD | Audio transmission, buffering and playback|

## Constraints

Constraint	Requirement
Hardware	MacBook Pro, Apple Silicon
Memory	24 GB unified memory (shared between CPU and GPU)
Application memory budget	Target ≤ 16 GB total
GPU acceleration	Metal / MPS / MLX
Model precision	FP16, INT8 or INT4 where supported
Languages	European languages initially, extensible to other languages (Moroccan would be awesome)
Model licences	Open-weight models permitting commercial use
Deployment	Local inference, no mandatory cloud services
Infrastructure budget	€0 additional cloud compute during local development
Concurrency	1 real-time session initially
Latency	p50 ≤ 1.5 s / p95 ≤ 2.5 s
Privacy	Audio processed locally





## Behaviour under overload

What should a user experience when the system is full? Decide now, build in M4.
