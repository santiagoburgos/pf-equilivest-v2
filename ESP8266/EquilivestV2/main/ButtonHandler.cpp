#include "ButtonHandler.h"
#include <Arduino.h>

ButtonHandler::ButtonHandler(int pin) : buttonPin(pin) {
  pinMode(buttonPin, INPUT_PULLUP);
}

bool ButtonHandler::read() {
  bool currentButtonState = digitalRead(buttonPin);

  buttonPressed = currentButtonState && !lastButtonState;

  lastButtonState = currentButtonState;
  return buttonPressed;
}