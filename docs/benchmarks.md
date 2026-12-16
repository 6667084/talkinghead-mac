# Benchmarks and scores

[简体中文](benchmarks.zh-CN.md)

Everything here was measured on one machine in December 2026: Mac Studio, M1 Ultra (20 CPU cores, 64 GPU cores),
64 GB, macOS 15.8.4. Upstream `Ampixa/talkinghead@973b8d4`, weights `ampixa/talkinghead@4b65dd2`, coremltools 9.0,
onnxruntime 1.32, torch 2.15 (for `--quality full`).

Test material: one 12.36-second Mandarin sentence (male voice, synthesised with VoxCPM2, seven pauses, thirteen
b/p/m onsets), a 600×720 frame of a stock-footage presenter as the photo, and 3-second and 16-second cuts of the
same footage as video sources. The footage is licensed stock and is not redistributed here; any front-facing
photo and speech clip reproduce the method.

Numbers marked *estimate* were extrapolated from a partial run. Everything else is a completed run.

## 1. The compute-unit fix

`bin/talkinghead.sh --bench`, warp network only, batch of 4 like the render loop:

| Compute units | ms per frame | Max output difference vs `ALL` |
| --- | --- | --- |
| `ALL` (upstream default) | 460.2 | 0 |
| `CPU_AND_GPU` (chosen here) | 24.4 | 0.00024 |
| `CPU_AND_NE` | 18.7 | 0.049 (not eligible) |
| `CPU_ONLY` | 64.5 | 0.012 |

On this chip `ALL` is slower than the CPU alone. `CPU_AND_NE` is the fastest but changes the output, and upstream's
own decoder check rejects the Neural Engine on this machine too (8.9 dB against a 40 dB minimum), so the selector
only considers `ALL` and `CPU_AND_GPU`, and only switches when the output matches within 0.005 and the gain is
over 20 %.

End to end, same photo, same 12.36 s of speech:

| | Wall time | Render loop | Peak memory |
| --- | --- | --- | --- |
| Upstream default (`TH_WARP_UNITS=ALL`) | 162.0 s | 492.8 ms/frame | 2.5 GB |
| Selected units | 21.0 s | 42.1 ms/frame | 1.7 GB |

That is 7.7× faster end to end and 11.7× in the render loop. The two videos agree at 59.3 dB PSNR on average and
51.2 dB on the worst frame, after H.264 encoding. Upstream reports 36.5 ms/frame on an M4 Pro and 39.9 on an M3
Pro with its defaults, so this is a problem of this chip family, not of the model; M1 hardware was not available
to upstream when they tested.

## 2. Speed and memory

| Source | Quality | Video | Wall time | Speed | Render loop | Peak memory |
| --- | --- | --- | --- | --- | --- | --- |
| Photo | fast | 12.36 s | 21.0 s | 1.7× | 42.1 ms/frame | 1.7 GB |
| Photo | full | 12.36 s | 42.4 s | 3.4× | 120.7 ms/frame | 2.1 GB |
| Photo | fast | 61.72 s | 73.0 s | 1.2× | 41.4 ms/frame | 2.5 GB |
| Photo | full | 61.72 s | 238.5 s | 3.9× | 150.5 ms/frame | 3.8 GB |
| 3 s clip, 25 fps | fast | 12.36 s | 32.7 s | 2.6× | 46.6 ms/frame | 2.6 GB |
| 16 s clip, 59.94 fps | fast | 12.36 s | 79.6 s | 6.4× | 48.5 ms/frame | 5.1 GB |

Speed is wall time divided by video length; 1× would be real time. Wall time covers the whole process: start-up,
model load (about 8 s), face registration, rendering, encoding. Peak memory is the parent's peak resident size
plus that of its largest child process. A video source costs extra because every source frame is registered
before rendering; the 16-second clip was also resampled from 59.94 to 25 fps first.

The first render after installation is slower (61 s for the 12-second clip) because Core ML compiles the models
and the compute-unit measurement runs once.

## 3. Lip-sync checks

`bin/talkinghead.sh --lipcheck`. Mouth opening is the inner-lip distance divided by face height, per frame.

| Render | Speaking | In pauses | Pause ÷ speaking | At b/p/m onsets | Eye opening | Head travel |
| --- | --- | --- | --- | --- | --- | --- |
| Photo mode, closed-mouth photo, fast | 0.0522 | 0.0421 | 0.81 | 0.0203 | 0.313 | 5.9 px |
| Photo mode, closed-mouth photo, full | 0.0454 | 0.0364 | 0.80 | 0.0156 | 0.311 | 5.9 px |
| Video mode, 3 s clip | 0.0722 | 0.0652 | 0.90 | 0.0341 | 0.339 | 28.0 px |
| Video mode, 16 s clip | 0.0815 | 0.0710 | 0.87 | 0.0426 | 0.345 | 28.5 px |
| Photo mode, **open-mouth photo** | 0.1128 | 0.1044 | 0.93 | 0.0859 | 0.307 | 6.1 px |
| Control: the original footage, the person saying something else | 0.0527 | 0.0498 | 0.95 | 0.0355 | 0.320 | 28.3 px |

How to read it:

- **Pause ÷ speaking** shows whether the mouth closes between phrases. The control, whose mouth has nothing to do
  with the audio, sits at 0.95. Photo mode reaches 0.80. Video mode is between the two, which matches what you
  see: the clip's own mouth movement leaks through.
- **At b/p/m onsets** the lips should meet. Photo mode gets down to 0.016–0.020, less than half its speaking
  average. The open-mouth photo never gets below 0.086: use a closed-mouth photo.
- **Eye opening** of 0.31 matches the real footage (0.32). The model does not stare.
- The plot in the README shows where photo mode falls short: in the first three pauses the mouth stays slightly
  open (about 0.04–0.08) and it only shuts completely in the later ones.

Limits of the method. It measures opening, not shape, so it cannot tell a correct vowel from a wrong one. The raw
correlation between loudness and opening was between 0.01 and 0.16 for every row including the control, so it is
printed but not used. There is one speaker, one face and one sentence. Nobody has scored these renders with
SyncNet, and upstream's own evaluation covers English and Nepali. Treat the table as a filter for gross failures.

## 4. Picture quality

Both renderers produce a face that is slightly softer than the source photo. `--quality full` (PyTorch on MPS) is
visibly sharper around the teeth and the face edge and costs about 3× the time. Paste-back into the original frame
left no visible seam in our renders. We have no reference-based quality score for this.

## 5. Candidates we rejected

The requirement was a production tool for short talking videos from a photo or a few seconds of footage, with a
ceiling of one to two hours of compute per minute of video.

| Candidate | What it offers | Result on this machine | Verdict |
| --- | --- | --- | --- |
| LongCat-Video-Avatar 1.6, MLX port, 4-bit, 576×672 | Full-frame video diffusion: body and gestures generated from speech | 7 of 8 denoising steps for a 29-frame (1.16 s) segment took 42–57 s each. *Estimate:* 25–30 minutes per 93-frame segment, about 7 hours per minute of video. Peak memory not captured. | Rejected on speed before quality was assessed. 8-bit weights and lower resolutions were not tried. |
| JoyVASA + LivePortrait, PyTorch MPS | Face animation from a photo | 136–226 s for the 12-second clip. Mouth opening in pauses 0.074–0.093, *higher* than while speaking (0.050–0.070): the mouth gapes in silence. Eye opening 0.39–0.41 against 0.32 for a real person. Adding noise to the silences reduced it to 0.044 in pauses against 0.047 speaking. | Rejected: open mouth in silence, startled eyes, 6–11× slower, no video source, and it needs the non-commercial InsightFace `buffalo_l` model. |
| Ampixa talkinghead, upstream defaults | This project's base | 162 s for the 12-second clip | Kept, after the compute-unit fix. |

The trade is explicit: the model we kept animates the face only. Hands and body move only if they already move
in the source clip.
