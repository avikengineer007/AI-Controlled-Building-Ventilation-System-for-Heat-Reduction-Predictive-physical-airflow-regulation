#include <Arduino.h>
#include <Wire.h>
#include <WiFi.h>
#include <WiFiClientSecure.h>
#include <PubSubClient.h>
#include <ArduinoJson.h>
#include <ESP32Servo.h>
#include <SensirionI2CSht4x.h>
#include <SensirionI2CScd4x.h>
#include <Adafruit_INA219.h>
#include <esp_task_wdt.h>

// Pin Map (ESP32-S3)
constexpr int PIN_I2C_SDA = 8;
constexpr int PIN_I2C_SCL = 9;
constexpr int PIN_FAN_INTAKE_PWM = 4;
constexpr int PIN_FAN_EXHAUST_PWM = 5;
constexpr int PIN_DAMPER_1_SERVO = 6;
constexpr int PIN_DAMPER_2_SERVO = 7;
constexpr int PIN_OCCUPANCY = 10;
constexpr int PIN_SMOKE_ALARM = 11;    // Active LOW
constexpr int PIN_MANUAL_OVERRIDE = 12; // Active LOW
constexpr int PIN_HEATER_MOSFET = 15;

constexpr uint8_t TCA9548A_ADDR = 0x70;
constexpr int WDT_TIMEOUT_S = 10;

// Credentials should be injected via build flags or NVS, never hardcoded in repo
#ifndef WIFI_SSID
#define WIFI_SSID "CHANGE_ME"
#endif
#ifndef WIFI_PASS
#define WIFI_PASS "CHANGE_ME"
#endif
#ifndef MQTT_HOST
#define MQTT_HOST "localhost"
#endif
#ifndef MQTT_USER
#define MQTT_USER "esp32_s3_01"
#endif
#ifndef MQTT_PASS
#define MQTT_PASS "CHANGE_ME"
#endif

SensirionI2CSht4x sht4x;
SensirionI2CScd4x scd4x;
Adafruit_INA219 ina219;
Servo damper1, damper2;
WiFiClientSecure tlsClient;
PubSubClient mqtt(tlsClient);

float cmdIntakePct = 15.0f;
float cmdExhaustPct = 15.0f;
float cmdDamper1Deg = 20.0f;
float cmdDamper2Deg = 20.0f;
unsigned long lastMqttCmdMs = 0;

void tcaSelect(uint8_t channel) {
    if (channel > 7) return;
    Wire.beginTransmission(TCA9548A_ADDR);
    Wire.write(1 << channel);
    Wire.endTransmission();
}

void applySafeActuators(float intakePct, float exhaustPct, float d1Deg, float d2Deg) {
    intakePct = constrain(intakePct, 0.0f, 100.0f);
    exhaustPct = constrain(exhaustPct, 0.0f, 100.0f);
    d1Deg = constrain(d1Deg, 0.0f, 90.0f);
    d2Deg = constrain(d2Deg, 0.0f, 90.0f);

    ledcWrite(0, (uint32_t)(intakePct * 2.55f));
    ledcWrite(1, (uint32_t)(exhaustPct * 2.55f));
    damper1.write((int)d1Deg);
    damper2.write((int)d2Deg);
}

void mqttCallback(char* topic, byte* payload, unsigned int length) {
    JsonDocument doc;
    if (deserializeJson(doc, payload, length) != DeserializationError::Ok) return;
    cmdIntakePct = doc["intake_fan_pct"] | cmdIntakePct;
    cmdExhaustPct = doc["exhaust_fan_pct"] | cmdExhaustPct;
    cmdDamper1Deg = doc["damper1_deg"] | cmdDamper1Deg;
    cmdDamper2Deg = doc["damper2_deg"] | cmdDamper2Deg;
    lastMqttCmdMs = millis();
}

void setup() {
    Serial.begin(115200);
    pinMode(PIN_OCCUPANCY, INPUT);
    pinMode(PIN_SMOKE_ALARM, INPUT_PULLUP);
    pinMode(PIN_MANUAL_OVERRIDE, INPUT_PULLUP);
    pinMode(PIN_HEATER_MOSFET, OUTPUT);
    digitalWrite(PIN_HEATER_MOSFET, LOW);

    // 25 kHz PWM for 12V 4-pin fans
    ledcSetup(0, 25000, 8);
    ledcAttachPin(PIN_FAN_INTAKE_PWM, 0);
    ledcSetup(1, 25000, 8);
    ledcAttachPin(PIN_FAN_EXHAUST_PWM, 1);

    damper1.attach(PIN_DAMPER_1_SERVO);
    damper2.attach(PIN_DAMPER_2_SERVO);

    // Safe actuator state on reboot
    applySafeActuators(15.0f, 15.0f, 20.0f, 20.0f);

    Wire.begin(PIN_I2C_SDA, PIN_I2C_SCL);
    ina219.begin();
    scd4x.begin(Wire);
    scd4x.startPeriodicMeasurement();

    esp_task_wdt_init(WDT_TIMEOUT_S, true);
    esp_task_wdt_add(NULL);

    WiFi.begin(WIFI_SSID, WIFI_PASS);
    mqtt.setServer(MQTT_HOST, 8883);
    mqtt.setCallback(mqttCallback);
}

void loop() {
    esp_task_wdt_reset();

    bool smokeAlarm = (digitalRead(PIN_SMOKE_ALARM) == LOW);
    bool manualOverride = (digitalRead(PIN_MANUAL_OVERRIDE) == LOW);

    if (smokeAlarm) {
        applySafeActuators(0.0f, 0.0f, 0.0f, 0.0f);
        digitalWrite(PIN_HEATER_MOSFET, LOW);
        delay(500);
        return;
    }

    if (manualOverride) {
        applySafeActuators(50.0f, 50.0f, 45.0f, 45.0f);
    } else if (millis() - lastMqttCmdMs > 120000UL) {
        // Local rule-based fallback when offline
        applySafeActuators(20.0f, 20.0f, 30.0f, 30.0f);
    } else {
        applySafeActuators(
            constrain(cmdIntakePct, 10.0f, 100.0f),
            constrain(cmdExhaustPct, 10.0f, 100.0f),
            constrain(cmdDamper1Deg, 10.0f, 90.0f),
            constrain(cmdDamper2Deg, 10.0f, 90.0f)
        );
    }

    delay(1000);
}
