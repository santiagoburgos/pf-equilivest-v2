#ifndef MPU6050HANDLER_H
#define MPU6050HANDLER_H

#include <MPU6050_light.h>
#include <Wire.h>

class MPU6050Handler {
  public:
    MPU6050Handler();
    void begin();
    void update();
    float getYaw();
    float getRoll();
    float getPitch();
    float getGyroX();
    float getGyroY();
    float getGyroZ();
  
  private:
    MPU6050 mpu;
};

#endif
