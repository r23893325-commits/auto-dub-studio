# SFX Vault (`sfx_vault/`)

Drop studio-grade `.wav` sound effects into this directory using `<vault_key>.wav` filenames to override AI generation (`Qwen3-TTS` vocal SFX and `AudioLDM2` discrete SFX).

Any cue in `plan.json["sfx_cues"]` with a matching `sfx_vault/<vault_key>.wav` file is automatically selected as **Layer 1 priority**, hard-trimmed at `-45 dBFS` for 0 ms onset latency, and duration-locked to `exact_end_ms - exact_start_ms`.

## Recommended Format
- **Container / Codec:** Uncompressed PCM `.wav` (`pcm_s16le` or `pcm_s24le`)
- **Sample Rate:** `48000 Hz` (or any standard rate; automatically resampled to 48 kHz)
- **Channels:** Stereo or Mono

## Recognized `vault_key` Filenames

| Filename (`sfx_vault/<vault_key>.wav`) | Category | Example `plan.json` Usage |
| :--- | :--- | :--- |
| `box_slide.wav` | Discrete Foley | `box_slide` — cardboard box sliding on wooden table |
| `cardboard_knock.wav` | Discrete Foley | `box_knock`, `hollow_tap` — hollow cardboard tapping |
| `cardboard_slap.wav` | Discrete Foley | `box_slap` — sharp cardboard box slap |
| `cartoon_boing.wav` | Discrete SFX | `boing_cash` — bright cartoon spring boing |
| `cartoon_pop.wav` | Discrete SFX | `box_pop` — clean cartoon bouncy pop |
| `cartoon_zip.wav` | Discrete SFX | `zip_run` — fast cartoon zip swoosh |
| `comedy_boom.wav` | Discrete SFX | `boom_1`, `boom_2` — punchy comedy explosion boom |
| `dramatic_gong.wav` | Discrete SFX | `dramatic_gong` — metallic gong hit with suspense ring |
| `heavy_thud.wav` | Discrete SFX | `box_thud` — deep heavy bass thud |
| `light_whoosh.wav` | Discrete SFX | `drop_whoosh` — fast light cartoon air whoosh |
| `magic_sparkle.wav` | Discrete SFX | `magic_snap_1`, `magic_snap_2` — finger snap + sparkle chime |
| `paper_thud.wav` | Discrete Foley | `cash_thud` — stack of paper cash thudding into box |
| `paper_whoosh.wav` | Discrete Foley | `paper_whoosh` — crisp paper swoosh |
| `sad_fail_horn.wav` | Discrete SFX | `sad_fail_sting` — comedic sad fail horn & downward sting |
| `slide_whistle.wav` | Discrete SFX | `slide_whistle` — classic cartoon slide whistle up/down |
| `viral_laugh_track.wav` | Vocal Override | `viral_end_laugh` — mocking belly laugh track |
| `viral_whoooa.wav` | Vocal Override | `viral_whoooa` — high-energy amazed exclamation |

> Any additional `vault_key` referenced in a custom `plan.json` maps automatically to `sfx_vault/<vault_key>.wav`.
