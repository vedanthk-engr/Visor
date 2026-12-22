// V.I.S.O.R. serial e-stop (ESP32 / Arduino Uno / Nano). Wiring: a normally-closed mushroom button between PIN and GND.
// The board sends "OK" every 100 ms while the button is up and "STOP" while it is pressed (or the wire is cut:
// normally-closed wiring makes a broken wire look like a press). The laptop stops the arm on "STOP" and also when
// no line arrives for 300 ms (cable pulled, board crashed): visor/safety/stop.py, config.yaml -> safety.stop.serial_port.
const int PIN = 4;                 // ESP32: GPIO4; Uno/Nano: D4
void setup() {
  Serial.begin(115200);
  pinMode(PIN, INPUT_PULLUP);      // NC button to GND keeps the pin LOW while the button is up
  pinMode(LED_BUILTIN, OUTPUT);
}
void loop() {
  bool pressed = digitalRead(PIN) == HIGH;   // button pressed (contact opened) or wire cut
  Serial.println(pressed ? "STOP" : "OK");
  digitalWrite(LED_BUILTIN, pressed ? HIGH : (millis() / 500) % 2);
  delay(100);
}
