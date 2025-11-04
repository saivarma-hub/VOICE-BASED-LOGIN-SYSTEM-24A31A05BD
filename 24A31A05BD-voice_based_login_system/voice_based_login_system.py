import os
import numpy as np
import sounddevice as sd
import librosa
import scipy.spatial.distance as dist

# === Configuration ===
SAMPLE_RATE = 22050   # Audio sampling rate
DURATION = 5           # Recording duration (seconds)
REFERENCE_FILE = "reference_voice.wav"  # Stored voice sample
THRESHOLD = 0.6        # Lower = stricter matching


def record_audio(filename):
    """Record audio and save as WAV."""
    print(f"🎙️ Recording for {DURATION} seconds...")
    audio = sd.rec(int(DURATION * SAMPLE_RATE), samplerate=SAMPLE_RATE, channels=1, dtype='float32')
    sd.wait()
    librosa.output.write_wav(filename, audio.flatten(), SAMPLE_RATE)
    print(f"✅ Saved recording as {filename}\n")


def extract_features(file_path):
    """Extract MFCC features from an audio file."""
    y, sr = librosa.load(file_path, sr=SAMPLE_RATE)
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)
    return np.mean(mfcc.T, axis=0)


def voice_match(ref_features, test_features):
    """Compare features using cosine similarity."""
    similarity = 1 - dist.cosine(ref_features, test_features)
    return similarity


def main():
    print("🔐 Voice-Based Login System")
    print("---------------------------\n")

    if not os.path.exists(REFERENCE_FILE):
        print("No reference voice found. Let's register your voice first.")
        record_audio(REFERENCE_FILE)
        print("✅ Registration complete! Run the program again to login.\n")
        return

    # Step 1: Record test voice
    test_file = "test_voice.wav"
    record_audio(test_file)

    # Step 2: Extract features
    ref_feat = extract_features(REFERENCE_FILE)
    test_feat = extract_features(test_file)

    # Step 3: Compare voices
    similarity = voice_match(ref_feat, test_feat)
    print(f"🔊 Voice similarity: {similarity:.2f}")

    if similarity >= THRESHOLD:
        print("\n✅ Login Successful! Welcome back 🎉")
    else:
        print("\n❌ Login Failed. Voice not recognized.")


if __name__ == "__main__":
    main()
