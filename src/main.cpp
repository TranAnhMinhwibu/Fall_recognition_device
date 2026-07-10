#include <Arduino.h>
#include <WiFi.h>
#include <Wire.h>
#include <Adafruit_MPU6050.h>
#include <Adafruit_Sensor.h>

#include "tensorflow/lite/micro/all_ops_resolver.h"
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/schema/schema_generated.h"

#include "model.h"


const char* WIFI_SSID     = "Wifi name";
const char* WIFI_PASSWORD = "Wifi password";

WiFiServer server(8080);
WiFiClient client;


#define I2C_SCL  4
#define I2C_SDA  5
#define LED_PIN  48

Adafruit_MPU6050 mpu;


#define SAMPLING_FREQ_HZ    20      // 20Hz
#define SAMPLING_PERIOD_MS  50      // 1000 / 20Hz = 50ms
#define WINDOW_SIZE         20      // WINDOW_SIZE lúc train (20 mẫu * 50ms = 1 giây/cửa sổ)
#define STRIDE_SAMPLES      10      // STRIDE lúc train (10 mẫu * 50ms = 0.5 giây trượt)
#define NUM_FEATURES        6       // accX,accY,accZ,gyrX,gyrY,gyrZ


const char* CLASS_NAMES[] = {
    "falling",
    "lying",
    "sitting",
    "standing",
    "walking",
};
const int NUM_CLASSES    = 5;
const int FALL_CLASS_IDX = 0; 

const float SCALER_MEAN[NUM_FEATURES] = {
    -0.718782f,   
    -0.064744f,   
    0.149557f,   
    -0.284770f,   
    -0.569556f,   
    0.251157f,   
};
const float SCALER_STD[NUM_FEATURES] = {
    0.372413f,   
    0.288767f,   
    0.536908f,   
    22.652686f,   
    17.217356f,   
    16.240464f,   
};


float gyroX_offset  = 0.0f;
float gyroY_offset  = 0.0f;
float gyroZ_offset  = 0.0f;
float accelX_offset = 0.0f;
float accelY_offset = 0.0f;
float accelZ_offset = 0.0f;

const float GRAVITY = 9.81f;

const tflite::Model*      tflite_model = nullptr;
tflite::MicroInterpreter* interpreter  = nullptr;
TfLiteTensor*             model_input  = nullptr;
TfLiteTensor*             model_output = nullptr;

const int kTensorArenaSize = 200 * 1024;
uint8_t*  tensor_arena     = nullptr;

float input_scale       = 1.0f;
int   input_zero_point  = 0;
float output_scale      = 1.0f;
int   output_zero_point = 0;


static float sample_buffer[WINDOW_SIZE][NUM_FEATURES];
int          sample_count = 0;


inline int8_t quantize(float raw, int feat_idx) {
    float norm = (raw - SCALER_MEAN[feat_idx]) / SCALER_STD[feat_idx];
    int   q    = (int)roundf(norm / input_scale) + input_zero_point;
    if (q >  127) q =  127;
    if (q < -128) q = -128;
    return (int8_t)q;
}


void fill_input_tensor() {
    for (int t = 0; t < WINDOW_SIZE; t++) {
        for (int f = 0; f < NUM_FEATURES; f++) {
            model_input->data.int8[t * NUM_FEATURES + f] =
                quantize(sample_buffer[t][f], f);
        }
    }
}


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

    accelZ_offset = accelZ_offset - GRAVITY;

    Serial.println("  Calibration done!");
    Serial.printf("  Gyro  offsets: X=%.4f Y=%.4f Z=%.4f\n",
        gyroX_offset, gyroY_offset, gyroZ_offset);
    Serial.printf("  Accel offsets: X=%.4f Y=%.4f Z=%.4f\n",
        accelX_offset, accelY_offset, accelZ_offset);
}


void setup() {
    Serial.begin(115200);
    delay(500);

    Wire.begin(I2C_SDA, I2C_SCL);
    if (!mpu.begin(0x68, &Wire)) {
        Serial.println("ERROR: MPU6050 not found!");
        while (1) delay(10);
    }
    mpu.setAccelerometerRange(MPU6050_RANGE_8_G);
    mpu.setGyroRange(MPU6050_RANGE_500_DEG);
    mpu.setFilterBandwidth(MPU6050_BAND_21_HZ);  

    neopixelWrite(LED_PIN, 0, 0, 0);
    calibrateSensor();
    neopixelWrite(LED_PIN, 0, 50, 0);

    WiFi.begin(WIFI_SSID, WIFI_PASSWORD);
    Serial.print("  Connecting WiFi...");
    while (WiFi.status() != WL_CONNECTED) {
        delay(500);
        Serial.print(".");
    }
    Serial.printf("\n  WiFi OK! IP: %s\n",
        WiFi.localIP().toString().c_str());
    server.begin();

    if (psramFound()) {
        Serial.printf("  PSRAM : %d KB  Free DRAM: %d KB\n",
            ESP.getPsramSize() / 1024,
            (int)(ESP.getFreeHeap() / 1024));
    } else {
        Serial.println("ERROR: PSRAM not found!");
        while (1);
    }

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

    tflite_model = tflite::GetModel(_content_sisfall_cnn_lstm_int8_tflite);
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

    int expected_input_len = WINDOW_SIZE * NUM_FEATURES;
    int actual_input_len   = model_input->bytes / sizeof(int8_t);
    if (actual_input_len != expected_input_len) {
        Serial.printf(
            "ERROR: Input tensor size mismatch! model=%d, code expects=%d "
            "(kiểm tra lại NUM_FEATURES/WINDOW_SIZE)\n",
            actual_input_len, expected_input_len);
        while (1);
    }

    int expected_output_len = NUM_CLASSES;
    int actual_output_len   = model_output->bytes / sizeof(int8_t);
    if (actual_output_len != expected_output_len) {
        Serial.printf(
            "ERROR: Output tensor size mismatch! model=%d, code expects=%d "
            "(kiểm tra lại NUM_CLASSES/CLASS_NAMES)\n",
            actual_output_len, expected_output_len);
        while (1);
    }

    input_scale       = model_input->params.scale;
    input_zero_point  = model_input->params.zero_point;
    output_scale      = model_output->params.scale;
    output_zero_point = model_output->params.zero_point;

    Serial.printf("  Input  : type=%d scale=%.6f zp=%d len=%d\n",
        model_input->type, input_scale, input_zero_point, actual_input_len);
    Serial.printf("  Output : type=%d scale=%.6f zp=%d len=%d\n",
        model_output->type, output_scale, output_zero_point, actual_output_len);
    Serial.printf("  Arena used: %d / %d bytes\n",
        (int)interpreter->arena_used_bytes(), kTensorArenaSize);

    Serial.println("\n  === READY ===\n");
}


void loop() {
    unsigned long t_start = millis();

    WiFiClient newClient = server.available();
    if (newClient) {
        client = newClient;
        Serial.println("[WiFi] Client connected!");
    }

    sensors_event_t a, g, temp;
    mpu.getEvent(&a, &g, &temp);

    float raw_ax = a.acceleration.x - accelX_offset;
    float raw_ay = a.acceleration.y - accelY_offset;
    float raw_az = a.acceleration.z - accelZ_offset;

    float raw_gx = g.gyro.x - gyroX_offset;
    float raw_gy = g.gyro.y - gyroY_offset;
    float raw_gz = g.gyro.z - gyroZ_offset;

    float ax = raw_ax / GRAVITY;
    float ay = raw_ay / GRAVITY;
    float az = raw_az / GRAVITY;

    float gx = raw_gx * 57.2958f;
    float gy = raw_gy * 57.2958f;
    float gz = raw_gz * 57.2958f;

    sample_buffer[sample_count][0] = ax;
    sample_buffer[sample_count][1] = ay;
    sample_buffer[sample_count][2] = az;
    sample_buffer[sample_count][3] = gx;
    sample_buffer[sample_count][4] = gy;
    sample_buffer[sample_count][5] = gz;
    sample_count++;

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

            String payload = "";
            for (int i = 0; i < NUM_CLASSES; i++) {
                payload += CLASS_NAMES[i];
                payload += ":";
                payload += String(scores[i] * 100.0f, 1);
                payload += "%";
                if (i < NUM_CLASSES - 1) payload += "|";
            }

            bool is_fall = (max_class == FALL_CLASS_IDX) &&
                           (scores[FALL_CLASS_IDX] * 100.0f > 60.0f);
            if (is_fall) {
                payload += "|***FALL***";
                neopixelWrite(LED_PIN, 80, 0, 0);
            } else {
                neopixelWrite(LED_PIN, 0, 50, 0);
            }

            Serial.println(payload);
            if (client && client.connected()) {
                client.println(payload);
            }

        } else {
            Serial.println("ERROR: Inference failed!");
        }

        int keep = WINDOW_SIZE - STRIDE_SAMPLES;
        memmove(
            &sample_buffer[0][0],
            &sample_buffer[STRIDE_SAMPLES][0],
            keep * NUM_FEATURES * sizeof(float)
        );
        sample_count = keep;
    }

    unsigned long elapsed = millis() - t_start;
    if (elapsed < SAMPLING_PERIOD_MS) {
        delay(SAMPLING_PERIOD_MS - elapsed);
    }
}