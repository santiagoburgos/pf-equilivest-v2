#include "MPU6050Handler.h"

MPU6050Handler::MPU6050Handler() : mpu(Wire) {}

void MPU6050Handler::begin() {
  Wire.begin();
  byte status = mpu.begin();
  mpu.upsideDownMounting = true;
  Serial.print(F("MPU6050 status: "));
  Serial.println(status);
  while (status != 0) { } 
  Serial.println(F("Calculating offsets, do not move MPU6050"));
  mpu.calcOffsets(); 
  Serial.println("Done!\n");
}

void MPU6050Handler::update() {
  mpu.update();
}

float MPU6050Handler::getYaw() {
  return mpu.getAngleZ();
}

float MPU6050Handler::getRoll() {
  return mpu.getAngleX();
}

float MPU6050Handler::getPitch() {
  return mpu.getAngleY();
}

float MPU6050Handler::getGyroX() {
  return mpu.getGyroX();
}

float MPU6050Handler::getGyroY() {
  return mpu.getGyroY();
}

float MPU6050Handler::getGyroZ() {
  return mpu.getGyroZ();
}
