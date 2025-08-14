# Voice Signal Analysis and Cepstral Processing

## Tổng quan

Repository này chứa các notebook Python để phân tích tín hiệu giọng nói và xử lý cepstral. Chúng ta sẽ tìm hiểu các khái niệm cơ bản từ mô phỏng tín hiệu giọng nói đến phân tích phổ tần và tính toán cepstrum.

## Files trong project

- `lfcc.ipynb`: Notebook về tính toán LFCC (Linear Frequency Cepstral Coefficients)
- `basic-cepsture.ipynb`: Notebook về phân tích cepstral cơ bản
- `README.md`: File giải thích này

## 1. CÁC THUẬT NGỮ CƠ BẢN

### 1.1 Tín hiệu và mô hình giọng nói

#### Glottal Pulse (Xung thanh quản)

- **Định nghĩa**: Xung kích thích từ dây thanh âm, tạo ra âm hữu thanh
- **Đặc điểm**: Chu kỳ, tần số cơ bản f₀ (pitch)
- **Công thức**: `period = fs / f0` (samples)
- **Ví dụ**: f₀ = 120 Hz → chu kỳ = 8.3 ms

#### Pitch (Tần số cơ bản - F₀)

- **Định nghĩa**: Tần số cơ bản của âm thanh, quyết định độ cao/thấp của giọng
- **Đơn vị**: Hz (Hertz)
- **Giá trị thông thường**:
  - Giọng nam: 80-180 Hz
  - Giọng nữ: 150-300 Hz
  - Trẻ em: 200-500 Hz

#### Harmonics (Tần số hài)

- **Định nghĩa**: Các bội số nguyên của tần số cơ bản
- **Công thức**: `harmonic_freq = n × f0` (n = 1, 2, 3, ...)
- **Ví dụ**: f₀ = 120 Hz → harmonics: 120, 240, 360, 480, ... Hz

#### Formants (Cộng hưởng ống thanh)

- **Định nghĩa**: Các tần số cộng hưởng của ống thanh, quyết định âm vị (vowel)
- **Ký hiệu**: F1, F2, F3, ...
- **Ví dụ cho âm /a/**:
  - F1 ≈ 800 Hz
  - F2 ≈ 1200 Hz
  - F3 ≈ 2500 Hz

### 1.2 Phân tích phổ tần

#### FFT (Fast Fourier Transform)

- **Mục đích**: Chuyển đổi tín hiệu từ miền thời gian sang miền tần số
- **Công thức**: `X(k) = Σ x(n) × e^(-j2πkn/N)`
- **Kết quả**: Spectrum phức (magnitude + phase)

#### Magnitude Spectrum (Phổ biên độ)

- **Định nghĩa**: `|X(k)| = sqrt(Re²(X(k)) + Im²(X(k)))`
- **Đặc điểm**: Hiển thị cường độ tại từng tần số
- **Đơn vị**: Linear hoặc dB scale

#### Power Spectrum (Phổ công suất)

- **Định nghĩa**: `P(k) = |X(k)|²`
- **Ý nghĩa**: Năng lượng tại từng tần số

#### Phase Spectrum (Phổ pha)

- **Định nghĩa**: `φ(k) = arctan(Im(X(k))/Re(X(k)))`
- **Ý nghĩa**: Thông tin về độ lệch pha

## 2. CEPSTRAL ANALYSIS (PHÂN TÍCH CEPSTRAL)

### 2.1 Khái niệm cơ bản

#### Log Spectrum (Phổ logarithm)

- **Công thức**: `log_spectrum = ln(|X(k)|)`
- **Mục đích**: Chuyển phép nhân thành phép cộng
- **Ý nghĩa**: `ln(Source × Filter) = ln(Source) + ln(Filter)`

#### Cepstrum

- **Định nghĩa**: "Spectrum của spectrum"
- **Công thức**: `cepstrum = IFFT(log_spectrum)`
- **Đơn vị**: Quefrency (giống thời gian, đo bằng giây)

#### Quefrency

- **Định nghĩa**: Miền "thời gian" của cepstrum (đảo ngược của frequency)
- **Đơn vị**: Seconds (s) hoặc milliseconds (ms)
- **Ý nghĩa**: Chu kỳ lặp lại trong phổ tần

### 2.2 Tách thành phần trong cepstrum

#### Spectral Envelope (Đường bao phổ)

- **Mục đích**: Thể hiện cấu trúc formant (vocal tract)
- **Cách tính**: Low-pass lifter cepstrum
- **Đặc điểm**: Smooth, biến đổi chậm theo tần số

#### Spectral Detail (Chi tiết phổ)

- **Mục đích**: Thể hiện cấu trúc harmonic (glottal source)
- **Cách tính**: `detail = original_spectrum / envelope`
- **Đặc điểm**: Fine structure, biến đổi nhanh theo tần số

#### Liftering

- **Định nghĩa**: "Filtering" trong miền cepstral
- **Mục đích**: Tách low quefrency (envelope) và high quefrency (detail)
- **Cutoff**: Thường 3-5 ms cho speech

## 3. QUY TRÌNH TÍNH TOÁN CEPSTRAL

### Bước 1: Chuẩn bị tín hiệu

```python
# Windowing (nếu cần)
windowed_signal = signal * window

# Pre-emphasis (nếu cần)
emphasized_signal = signal[1:] - 0.97 * signal[:-1]
```

### Bước 2: FFT

```python
# Tính FFT
spectrum = fft(signal, n_fft)
magnitude_spectrum = np.abs(spectrum[:n_fft//2+1])
```

### Bước 3: Log Spectrum

```python
# Tính log spectrum
log_spectrum = np.log(magnitude_spectrum + eps)
```

### Bước 4: Cepstrum

```python
# Tạo spectrum đối xứng cho IFFT thực
log_spectrum_full = np.concatenate([log_spectrum, log_spectrum[-2:0:-1]])

# Tính cepstrum
cepstrum = np.real(ifft(log_spectrum_full))
```

### Bước 5: Phát hiện Pitch

```python
# Tìm peak trong cepstrum
pitch_range = cepstrum[pitch_start:pitch_end]
pitch_peak = np.argmax(np.abs(pitch_range)) + pitch_start
pitch_quefrency = pitch_peak / fs
f0_detected = 1.0 / pitch_quefrency
```

### Bước 6: Tách Envelope và Detail

```python
# Low-pass lifter
cepstrum_liftered = cepstrum.copy()
cepstrum_liftered[cutoff:-cutoff] = 0

# Envelope
envelope_log = np.real(fft(cepstrum_liftered))
spectral_envelope = np.exp(envelope_log[:n_fft//2+1])

# Detail
spectral_detail = magnitude_spectrum / (spectral_envelope + eps)
```

## 4. MỐI QUAN HỆ GIỮA CÁC KHÁI NIỆM

### 4.1 Source-Filter Model

```text
Voice Signal = Glottal Source ⊛ Vocal Tract Filter
```

- **Glottal Source**: Tạo harmonics (fine structure)
- **Vocal Tract**: Tạo formants (coarse structure)

### 4.2 Frequency Domain

```text
Spectrum = Source Spectrum × Filter Spectrum
Log Spectrum = Log(Source) + Log(Filter)
```

### 4.3 Cepstral Domain

```text
Cepstrum = IFFT(Log Spectrum)
Low Quefrency → Spectral Envelope (Formants)
High Quefrency → Spectral Detail (Harmonics)
```

### 4.4 Pitch Detection

```text
Pitch Peak Location = 1/F0 (quefrency domain)
F0 = 1 / (pitch_peak_sample / sampling_rate)
```

## 5. ỨNG DỤNG THỰC TẾ

### 5.1 Speech Processing

- **Pitch detection**: Phát hiện F0 từ cepstrum peak
- **Formant analysis**: Từ spectral envelope
- **Voice conversion**: Tách source và filter
- **Speech synthesis**: Kết hợp source và filter

### 5.2 Feature Extraction

- **MFCC**: Mel-Frequency Cepstral Coefficients
- **LFCC**: Linear-Frequency Cepstral Coefficients
- **Speech recognition**: Sử dụng cepstral coefficients
- **Speaker identification**: Đặc trưng formant và pitch

## 6. THAM SỐ QUAN TRỌNG

### 6.1 Sampling và FFT

- **Sampling rate**: 16 kHz (speech), 44.1 kHz (audio)
- **FFT length**: 512, 1024, 2048 points
- **Window**: Hamming, Hanning (25-30 ms)
- **Overlap**: 50-75%

### 6.2 Cepstral Parameters

- **Lifter cutoff**: 3-5 ms cho speech
- **Cepstral coefficients**: 12-13 đầu tiên
- **Pitch range**: 50-500 Hz (2-20 ms quefrency)

## 7. CODE EXAMPLES

Xem chi tiết trong các notebook:

- `basic-cepsture.ipynb`: Mô phỏng và phân tích cepstral
- `lfcc.ipynb`: Tính toán LFCC features

## 8. REFERENCES

1. Rabiner, L. & Juang, B. (1993). Fundamentals of Speech Recognition
2. Quatieri, T. (2002). Discrete-Time Speech Signal Processing
3. Benesty, J. et al. (2007). Springer Handbook of Speech Processing
4. O'Shaughnessy, D. (1999). Speech Communications: Human and Machine

---

*Tài liệu này cung cấp kiến thức cơ bản về phân tích cepstral trong xử lý tín hiệu giọng nói. Để hiểu sâu hơn, hãy chạy các notebook và thực hành với dữ liệu thực tế.*
