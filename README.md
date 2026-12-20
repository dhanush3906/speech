# EXPERIMENT – 6
# SPEECH SIGNAL PROCESSING AND RECOGNITION USING SCILAB AND PYTHON

## AIM

To record a speech signal, analyze its time-domain and frequency-domain characteristics using SCILAB, and perform speech recognition using Python and the Whisper speech recognition model through the Groq API.

## APPARATUS REQUIRED

1. Personal Computer.
2. SCILAB software.
3. Python 3.x.
4. Visual Studio Code.
5. Microphone for recording audio.
6. Internet connection for speech recognition using the Groq API.

## SOFTWARE / LIBRARIES REQUIRED

- SCILAB – For speech signal processing and frequency analysis.
- Python – For speech recognition.
- NumPy (FFT functionality is handled directly by Scilab in this experiment).
- Groq Python SDK – For accessing the speech recognition API.
- python-dotenv – For loading API credentials securely.
- Whisper Large V3 Turbo – Speech recognition model.

## THEORY

Speech is an acoustic signal produced by human speech organs. It is a non-stationary signal because its frequency and amplitude characteristics change with time.

Digital Signal Processing (DSP) is used to analyze speech signals by converting them into digital samples and examining their characteristics.

The important concepts involved in this experiment are:

**1. Sampling:**

Sampling is the process of converting a continuous-time audio signal into discrete-time samples at a fixed sampling frequency.

**2. Time-Domain Analysis:**

The time-domain representation shows the variation of signal amplitude with respect to time. It helps in understanding the speech signal's duration and amplitude variations.

**3. Fast Fourier Transform (FFT):**

FFT is an efficient algorithm used to convert a signal from the time domain into the frequency domain. It helps identify the different frequency components present in the speech signal.

**4. Frequency Spectrum:**

The frequency spectrum represents the magnitude of different frequency components present in the recorded speech signal.

**5. Speech Recognition:**

Speech recognition is the process of converting spoken language into textual information. In this experiment, Python communicates with the Groq API, which uses the Whisper model to recognize the recorded speech and generate its textual representation.

## PROCEDURE

1. Record a speech signal using a microphone.
2. Save the recorded audio in WAV format as `audio.wav`.
3. Open SCILAB and load the recorded audio file using the `wavread()` function.
4. Obtain the sampling frequency, number of samples and duration of the audio signal.
5. Generate and plot the time-domain representation of the speech signal.
6. Apply the Fast Fourier Transform (FFT) to convert the speech signal into the frequency domain.
7. Calculate the magnitude spectrum and generate the frequency-domain plot.
8. Identify the dominant frequency component of the recorded signal.
9. Open Python in Visual Studio Code and load the same WAV audio file.
10. Send the audio file to the Groq API using the Whisper speech recognition model.
11. Obtain and display the recognized textual content.
12. Compare the original spoken sentence with the recognized text.

## PROGRAM

### PART A – SCILAB PROGRAM FOR SPEECH SIGNAL ANALYSIS

```scilab
clc;
clear;
close;

// Load audio file
[y, Fs, bits] = wavread("audio.wav");

// Convert stereo audio into mono
if size(y, 1) > 1 then
    y = (y(1,:) + y(2,:)) / 2;
else
    y = y(1,:);
end

// Calculate audio parameters
N = length(y);
duration = N / Fs;

disp("AUDIO INFORMATION");
disp("Sampling Frequency: " + string(Fs));
disp("Number of Samples: " + string(N));
disp("Duration: " + string(duration));

// Generate time axis
t = (0:N-1) / Fs;

// Plot time-domain waveform
scf(1);
plot(t, y);
xlabel("Time (Seconds)");
ylabel("Amplitude");
title("Recorded Audio - Time Domain");
xgrid();

// Apply FFT
Y = fft(y);

// Calculate magnitude spectrum
P2 = abs(Y) / N;

// Extract positive frequency components
halfN = floor(N/2) + 1;
P1 = P2(1:halfN);

// Correct magnitude values
if modulo(N, 2) == 0 then
    P1(2:halfN-1) = 2 * P1(2:halfN-1);
else
    P1(2:halfN) = 2 * P1(2:halfN);
end

// Generate frequency axis
f = (0:halfN-1) * Fs / N;

// Plot frequency spectrum
scf(2);
plot(f, P1);
xlabel("Frequency (Hz)");
ylabel("Magnitude");
title("Frequency Spectrum Using FFT");
xgrid();

// Find dominant frequency
[maxValue, index] = max(P1(2:halfN));
dominantFrequency = f(index + 1);

disp("FREQUENCY ANALYSIS");
disp("Dominant Frequency: " + string(dominantFrequency) + " Hz");

disp("Speech signal analysis completed!");
```

### PART B – PYTHON PROGRAM FOR SPEECH RECOGNITION

```python
import os
from pathlib import Path

from dotenv import load_dotenv
from groq import Groq

# Load environment variables
BASE_DIR = Path(__file__).parent
load_dotenv(BASE_DIR / ".env")

# Get API key
api_key = os.getenv("GROQ_API_KEY")

if not api_key:
    raise ValueError("GROQ_API_KEY not found!")

# Initialize Groq client
client = Groq(api_key=api_key)

# Load recorded audio
audio_path = BASE_DIR / "audio.wav"

if not audio_path.exists():
    raise FileNotFoundError("Audio file not found!")

# Perform speech recognition
print("Processing audio...")

with open(audio_path, "rb") as audio_file:

    transcription = client.audio.transcriptions.create(
        file=audio_file,
        model="whisper-large-v3-turbo",
        response_format="json"
    )

# Display recognized text
recognized_text = transcription.text

print("\\nSPEECH RECOGNITION RESULT")
print("-------------------------")
print(recognized_text)

# Save recognized text
output_path = BASE_DIR / "transcription.txt"

with open(output_path, "w", encoding="utf-8") as file:
    file.write(recognized_text)

print("\\nTranscription saved successfully!")
```

## OUTPUT

The following outputs were obtained:

**1. Time-Domain Representation:**

<img width="756" height="706" alt="image" src="https://github.com/user-attachments/assets/f1fc17b9-17ce-47ed-9b70-b1a563da3ffe" />

**2. Frequency-Domain Representation:**

<img width="750" height="702" alt="image" src="https://github.com/user-attachments/assets/f378d1ef-c682-4904-a0f4-b25e1c32e867" />


**4. Speech Recognition Output:**

<img width="1647" height="1198" alt="image" src="https://github.com/user-attachments/assets/4c6a6477-c762-4c75-96da-e494f20e5170" />


**5. Recognized Text:**

`Hey there, how are you? Hope you are doing great.`
 
## RESULT

Thus, the speech signal was successfully recorded and analyzed using SCILAB through time-domain representation and Fast Fourier Transform (FFT). Speech recognition was performed using Python and the Whisper model, and the spoken content was successfully converted into textual form.
