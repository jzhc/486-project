"""Convert any audio file to 48 kHz mono WAV (RNNoise only works at 48 kHz).

    python development/tools/convert_to_48k.py input.mp3 output.wav
"""
import sys

import librosa
import soundfile as sf

if len(sys.argv) != 3:
    sys.exit(__doc__)
input_file, output_file = sys.argv[1], sys.argv[2]

print(f"Loading and resampling {input_file} to 48 kHz mono...")
audio_data, _ = librosa.load(input_file, sr=48000, mono=True)
sf.write(output_file, audio_data, 48000)
print(f"Saved {output_file} ({len(audio_data) / 48000:.1f} s)")
