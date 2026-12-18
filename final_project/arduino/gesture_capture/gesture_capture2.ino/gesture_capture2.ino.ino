#include <Arduino_LSM9DS1.h>

//settings
const int NUM_SAMPLES = 220; //how many samples to record (ca 1.5s at 119hz)
const int PRE_TRIGGER = 20; //how many samples before the triggered event to save and prepend the recorded data with (ca0.17s)
const float THRESHOLD = 0.35; //magnitude that |a| has to differ from one for the recording to start
const int COOLDOWN_MS = 1000; //1s pause between recordings

//ringbuffer with PRETRIGGER amount of slots
float ring[PRE_TRIGGER][6]; //20 slots, each having  channels(ax ay az gx gy gz)
int ringIdx = 0;
bool ringFull = false;

void printSample(const float s[6]){
  for (int i = 0; i < 6; i++){
    Serial.print(s[i], 3); //prints with three decimal precision
    Serial.print(i < 5 ? ',' : '\n');
  }
}

//IMPORTNT: the lines have to start with # as the py logger relies on this char for indentifying an info line
void printInfo(){
  Serial.print("# accel rate (hz): ");
  Serial.println(IMU.accelerationSampleRate());

  Serial.print("# gyro rate (hz): ");
  Serial.println(IMU.gyroscopeSampleRate());

  Serial.print("# samples per gesture: ");
  Serial.println(NUM_SAMPLES);
  
  Serial.print("# num pretrigger samples: ");
  Serial.println(PRE_TRIGGER);

  Serial.print("# threshold (g): ");
  Serial.println(THRESHOLD);

  Serial.println("# ready :^]");
}

//reads accel and gyro data into sample s. Returns false if no new sample is ready.
bool readSample(float s[6]){
  if (!IMU.accelerationAvailable() || !IMU.gyroscopeAvailable()){
    return false;
  }
  IMU.readAcceleration(s[0], s[1], s[2]); //puts ax ay az in the three first channels of sample
  IMU.readGyroscope(s[3], s[4], s[5]); //puts gx gy gz in the three last channels of a sample
  return true;
}


void setup() {
  Serial.begin(115200); //opens serial
  while(!Serial); //waits for a program on the pc to open the port
  pinMode(LED_BUILTIN, OUTPUT);

  if(!IMU.begin()){
    Serial.println("ERROR: failed to initialize IMU");
    while(1); //endless loop of arduino despair
  }
  printInfo();

}

void loop() {
  //if py logger sends 'i' -> print info
  while(Serial.available()){
    if (Serial.read() == 'i'){
      printInfo();
    }
  }

  float s[6];
  if (!readSample(s)){
    return;
  }

  float magn = sqrt(s[0] * s[0] + s[1] * s[1] + s[2] * s[2]); //magnitude of acc
  bool moving = fabs(magn - 1) > THRESHOLD;

  //if not moving of buffer not filled: store values and wait
  if (!moving || !ringFull){
    memcpy(ring[ringIdx], s, sizeof(s));
    ringIdx = (ringIdx + 1) % PRE_TRIGGER;
    if (ringIdx == 0){
      ringFull = true;
    }
    return;
  }

  //triggered if gets past previous block: send buffered samples (oldest first), then rest of window
  digitalWrite(LED_BUILTIN, HIGH);
  Serial.println("BEGIN");
  for (int i = 0; i < PRE_TRIGGER; i++){
    printSample(ring[(ringIdx + i) % PRE_TRIGGER]);
  }
  printSample(s);

  int n = PRE_TRIGGER + 1;
  while (n < NUM_SAMPLES){
    if (readSample(s)){
      printSample(s);
      n++;
    }
  }
  Serial.println("END");
  digitalWrite(LED_BUILTIN, LOW);

  //after recording a gesture: cooldown and reset ring buffer (not thrown away but will be overwritten next recording)
  delay(COOLDOWN_MS);
  while(readSample(s));
  ringIdx = 0;
  ringFull = false;
}
