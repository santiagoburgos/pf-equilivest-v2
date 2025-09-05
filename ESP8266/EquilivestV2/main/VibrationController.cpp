#include "VibrationController.h"
#include <Arduino.h>  
bool  on = false;

void VibrationController::begin(int pin) {
  vibPin = pin;
  pinMode(vibPin, OUTPUT);

  time_change = millis();
}

void VibrationController::control(int fallRisk) {
  fallRisk = constrain(fallRisk, 0, 100);
  unsigned long dutyTime = map(fallRisk, 0, 100, 0, 100);
  unsigned long period = 100;

  unsigned long time = millis();
  unsigned long elapsedTime = time - time_change;

  if (on) {
      digitalWrite(vibPin, LOW);
      on = false;
      time_change = time;
  }
  else {
    if (elapsedTime >= (period - dutyTime)) {
      digitalWrite(vibPin, HIGH);
      on = true;
      time_change = time;
    }
  }
  // if(fallRisk >= 20)
  // {
  //   digitalWrite(vibPin, 255);
  //   digitalWrite(vibPin, 0);
  // }
  // int dutyCycle = map(fallRisk, 0, 100, 50, 255);
  // Serial.println(dutyCycle);

  // analogWrite(vibPin, dutyCycle);
  // unsigned long time = millis();
  // if (fallRisk < 30)
  // {
  //   period = 1000;
  // } 
  // else if (fallRisk < 50)
  // {
  //   period = 500;
  // } 
  // else if (fallRisk < 80)
  // {
  //   period = 250;
  // }
  // else
  // {
  //   period = 0;
  // }

  // if (period == 1000)
  // {
  //   digitalWrite(vibPin, LOW);
  //   on = false;
  // }
  // else if(period == 0)
  // {
  //   digitalWrite(vibPin, HIGH);
  //   on = true;
  // }
  // else
  // {
  //   if (!on) {
  //     if ((time - time_change) > period) {
  //       digitalWrite(vibPin, HIGH);
  //       on = true;
  //       time_change = millis();
  //     }
  //   } else {
  //     if ((time - time_change) > period) {
  //       digitalWrite(vibPin, LOW);
  //       on = false;
  //       time_change = millis();
  //     }
  //   }
  // }
}
