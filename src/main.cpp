
#include <Arduino.h>
#include <WiFi.h>
#include <Wire.h>
#include <Adafruit_MPU6050.h>
#include <Adafruit_Sensor.h>

#include "tensorflow/lite/micro/all_ops_resolver.h"
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/schema/schema_generated.h"

#include "model.h"


const char* WIFI_SSID     = "Mafty Navue Erin";
const char* WIFI_PASSWORD = "Hathaway";

WiFiServer server(8080);
WiFiClient client;


#define I2C_SCL  4
#define I2C_SDA  5
#define LED_PIN  48  

Adafruit_MPU6050 mpu;


#define SAMPLING_FREQ_HZ    20
#define SAMPLING_PERIOD_MS  50     
#define WINDOW_SIZE         50
#define STRIDE_SAMPLES      25
#define NUM_FEATURES        6


const char* CLASS_NAMES[] = {
    "fall",
    "lying",
    "sitting",
    "standing",
    "walking",
};
const int NUM_CLASSES    = 5;
const int FALL_CLASS_IDX = 0;

// =========================================================
// NORMALIZATION
// Python không dùng StandardScaler -> để 0/1
// Nếu có thêm scaler thì điền giá trị thực vào đây
// =========================================================

const float SCALER_MEAN[NUM_FEATURES] = {0, 0, 0, 0, 0, 0};
const float SCALER_STD[NUM_FEATURES]  = {1, 1, 1, 1, 1, 1};

// =========================================================
// CALIBRATION OFFSETS — khớp với code thu dữ liệu
// Cả accel lẫn gyro đều trừ offset
// AccelZ offset = mean_Z - GRAVITY (loại bỏ trọng lực)
// =========================================================

float gyroX_offset  = 0.0f;
float gyroY_offset  = 0.0f;
float gyroZ_offset  = 0.0f;
float accelX_offset = 0.0f;
float accelY_offset = 0.0f;
float accelZ_offset = 0.0f;   // = mean_accelZ - 9.81

const float GRAVITY = 9.81f;

// =========================================================
// TFLITE
// =========================================================

const tflite::Model*      tflite_model = nullptr;
tflite::MicroInterpreter* interpreter  = nullptr;
TfLiteTensor*             model_input  = nullptr;
TfLiteTensor*             model_output = nullptr;

const int kTensorArenaSize = 200 * 1024;   // 200KB từ PSRAM
uint8_t*  tensor_arena     = nullptr;

float input_scale       = 1.0f;
int   input_zero_point  = 0;
float output_scale      = 1.0f;
int   output_zero_point = 0;

// =========================================================
// SLIDING WINDOW BUFFER
// =========================================================

static float sample_buffer[WINDOW_SIZE][NUM_FEATURES];
int          sample_count = 0;

// =========================================================
// HELPER: normalize + quantize float -> int8
// =========================================================

inline int8_t quantize(float raw, int feat_idx) {
    float norm = (raw - SCALER_MEAN[feat_idx]) / SCALER_STD[feat_idx];
    int   q    = (int)roundf(norm / input_scale) + input_zero_point;
    if (q >  127) q =  127;
    if (q < -128) q = -128;
    return (int8_t)q;
}

// =========================================================
// HELPER: copy sample_buffer -> input tensor
// =========================================================

void fill_input_tensor() {
    for (int t = 0; t < WINDOW_SIZE; t++) {
        for (int f = 0; f < NUM_FEATURES; f++) {
            model_input->data.int8[t * NUM_FEATURES + f] =
                quantize(sample_buffer[t][f], f);
        }
    }
}

// =========================================================
// CALIBRATION — khớp hoàn toàn với code thu dữ liệu
// =========================================================

void calibrateSensor() {
    Serial.println("  Starting calibration... Keep STILL!");
    delay(3000);

    for (int i = 0; i < 1000; i++) {
        sensors_event_t a, g, temp;
        mpu.getEvent(&a, &g, &temp);

        gyroX_offset  += g.gyro.x;
        gyroY_offset  += g.gyro.y;
        gyroZ_offset  += g.gyro.z;

        accelX_offset += a.acceleration.x;
        accelY_offset += a.acceleration.y;
        accelZ_offset += a.acceleration.z;

        delay(3);
    }

    gyroX_offset  /= 1000.0f;
    gyroY_offset  /= 1000.0f;
    gyroZ_offset  /= 1000.0f;

    accelX_offset /= 1000.0f;
    accelY_offset /= 1000.0f;
    accelZ_offset /= 1000.0f;

    // Loại bỏ trọng lực khỏi trục Z — khớp code thu thập
    accelZ_offset = accelZ_offset - GRAVITY;

    Serial.println("  Calibration done!");
    Serial.printf("  Gyro  offsets: X=%.4f Y=%.4f Z=%.4f\n",
        gyroX_offset, gyroY_offset, gyroZ_offset);
    Serial.printf("  Accel offsets: X=%.4f Y=%.4f Z=%.4f\n",
        accelX_offset, accelY_offset, accelZ_offset);
}

// =========================================================
// SETUP
// =========================================================

void setup() {
    Serial.begin(115200);
    delay(500);

    // --- MPU6050 ---
    // !! PHẢI khớp với code thu dữ liệu !!
    Wire.begin(I2C_SDA, I2C_SCL);
    if (!mpu.begin(0x68, &Wire)) {
        Serial.println("ERROR: MPU6050 not found!");
        while (1) delay(10);
    }
    mpu.setAccelerometerRange(MPU6050_RANGE_8_G);     // ±8G  — khớp code thu thập
    mpu.setGyroRange(MPU6050_RANGE_500_DEG);          // ±500 — khớp code thu thập
    mpu.setFilterBandwidth(MPU6050_BAND_21_HZ);

    neopixelWrite(LED_PIN, 0, 0, 0);
    calibrateSensor();
    neopixelWrite(LED_PIN, 0, 50, 0);   // xanh lá = sẵn sàng

    // --- WiFi ---
    WiFi.begin(WIFI_SSID, WIFI_PASSWORD);
    Serial.print("  Connecting WiFi...");
    while (WiFi.status() != WL_CONNECTED) {
        delay(500);
        Serial.print(".");
    }
    Serial.printf("\n  WiFi OK! IP: %s\n",
        WiFi.localIP().toString().c_str());
    server.begin();

    // --- RAM info ---
    if (psramFound()) {
        Serial.printf("  PSRAM : %d KB  Free DRAM: %d KB\n",
            ESP.getPsramSize() / 1024,
            (int)(ESP.getFreeHeap() / 1024));
    } else {
        Serial.println("ERROR: PSRAM not found!");
        while (1);
    }

    // --- Cấp phát tensor_arena từ PSRAM ---
    tensor_arena = (uint8_t*)heap_caps_aligned_alloc(
        16, kTensorArenaSize,
        MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT
    );
    if (!tensor_arena) {
        Serial.println("ERROR: Cannot alloc tensor_arena!");
        while (1);
    }
    Serial.printf("  Arena: %dKB @ PSRAM 0x%08X\n",
        kTensorArenaSize / 1024, (uint32_t)tensor_arena);

    // --- Load model ---
    tflite_model = tflite::GetModel(_content_sisfall_cnn_lstm_int8_tflite);//_content_model_lstm_int8_tflite
    if (tflite_model->version() != TFLITE_SCHEMA_VERSION) {
        Serial.printf("ERROR: schema mismatch %d vs %d\n",
            tflite_model->version(), TFLITE_SCHEMA_VERSION);
        while (1);
    }

    static tflite::AllOpsResolver resolver;
    static tflite::MicroInterpreter static_interpreter(
        tflite_model, resolver,
        tensor_arena, kTensorArenaSize
    );
    interpreter = &static_interpreter;

    if (interpreter->AllocateTensors() != kTfLiteOk) {
        Serial.printf("ERROR: AllocateTensors failed! Arena=%dKB\n",
            kTensorArenaSize / 1024);
        while (1);
    }

    model_input  = interpreter->input(0);
    model_output = interpreter->output(0);

    input_scale       = model_input->params.scale;
    input_zero_point  = model_input->params.zero_point;
    output_scale      = model_output->params.scale;
    output_zero_point = model_output->params.zero_point;

    Serial.printf("  Input  : type=%d scale=%.6f zp=%d\n",
        model_input->type, input_scale, input_zero_point);
    Serial.printf("  Output : type=%d scale=%.6f zp=%d\n",
        model_output->type, output_scale, output_zero_point);
    Serial.printf("  Arena used: %d / %d bytes\n",
        (int)interpreter->arena_used_bytes(), kTensorArenaSize);

    Serial.println("\n  === READY ===\n");
}

// =========================================================
// LOOP
// =========================================================

void loop() {
    unsigned long t_start = millis();

    // Nhận WiFi client mới
    WiFiClient newClient = server.available();
    if (newClient) {
        client = newClient;
        Serial.println("[WiFi] Client connected!");
    }

    // Đọc cảm biến
    sensors_event_t a, g, temp;
    mpu.getEvent(&a, &g, &temp);

    // -------------------------------------------------------
    // Xử lý đơn vị KHỚP VỚI CODE THU DỮ LIỆU:
    //
    // Code thu thập:
    //   real_ax = a.acceleration.x - accelX_offset  (m/s², raw)
    //   real_gx = g.gyro.x - gyroX_offset           (rad/s, raw)
    //
    // KHÔNG convert sang G hay deg/s
    // -------------------------------------------------------
    float raw_ax = a.acceleration.x - accelX_offset;
    float raw_ay = a.acceleration.y - accelY_offset;
    float raw_az = a.acceleration.z - accelZ_offset; // Z đã trừ gravity (m/s²)

    float raw_gx = g.gyro.x - gyroX_offset;
    float raw_gy = g.gyro.y - gyroY_offset;
    float raw_gz = g.gyro.z - gyroZ_offset;

    // Ép kiểu (Convert) cho KHỚP HOÀN TOÀN với Python
    float ax = raw_ax / 9.81f;           // m/s² -> G
    float ay = raw_ay / 9.81f;
    float az = raw_az / 9.81f;

    float gx = raw_gx * 57.2958f;        // rad/s -> deg/s
    float gy = raw_gy * 57.2958f;
    float gz = raw_gz * 57.2958f;

    sample_buffer[sample_count][0] = ax;
    sample_buffer[sample_count][1] = ay;
    sample_buffer[sample_count][2] = az;
    sample_buffer[sample_count][3] = gx;
    sample_buffer[sample_count][4] = gy;
    sample_buffer[sample_count][5] = gz;
    sample_count++;
    // Khi đủ 1 window
    if (sample_count == WINDOW_SIZE) {

        fill_input_tensor();

        if (interpreter->Invoke() == kTfLiteOk) {

            float max_score = -1e9f;
            int   max_class = 0;
            float scores[NUM_CLASSES];

            for (int i = 0; i < NUM_CLASSES; i++) {
                scores[i] = ((float)model_output->data.int8[i]
                             - (float)output_zero_point) * output_scale;
                if (scores[i] > max_score) {
                    max_score = scores[i];
                    max_class = i;
                }
            }

            // Build payload
            String payload = "";
            for (int i = 0; i < NUM_CLASSES; i++) {
                payload += CLASS_NAMES[i];
                payload += ":";
                payload += String(scores[i] * 100.0f, 1);
                payload += "%";
                if (i < NUM_CLASSES - 1) payload += "|";
            }

            // Cảnh báo ngã
            bool is_fall = (max_class == FALL_CLASS_IDX) &&
                           (scores[FALL_CLASS_IDX] * 100.0f > 60.0f);
            if (is_fall) {
                payload += "|***FALL***";
                neopixelWrite(LED_PIN, 80, 0, 0);    // đỏ
            } else {
                neopixelWrite(LED_PIN, 0, 50, 0);    // xanh lá
            }

            Serial.println(payload);
            if (client && client.connected()) {
                client.println(payload);
            }

        } else {
            Serial.println("ERROR: Inference failed!");
        }

        // Sliding window
        int keep = WINDOW_SIZE - STRIDE_SAMPLES;
        memmove(
            &sample_buffer[0][0],
            &sample_buffer[STRIDE_SAMPLES][0],
            keep * NUM_FEATURES * sizeof(float)
        );
        sample_count = keep;
    }

    // Giữ đúng 20Hz — khớp delay(50) trong code thu thập
    unsigned long elapsed = millis() - t_start;
    if (elapsed < SAMPLING_PERIOD_MS) {
        delay(SAMPLING_PERIOD_MS - elapsed);
    }
}