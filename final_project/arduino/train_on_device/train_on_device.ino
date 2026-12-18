#include <aifes.h>
#include <Arduino_LSM9DS1.h>
//#include "train_data.h" on board trainig  data for test training run

//--------------------------LAYER DEFINITIONS--------------------
uint16_t input_shape[]                = {1, 1, 220, 3}; //samples per forward pass, height, width, channels
ailayer_input_f32_t input_layer       = AILAYER_INPUT_F32_A(4, input_shape); //dimension, shape
ailayer_conv2d_t conv2d_layer_1       = AILAYER_CONV2D_F32_A(8, HW(1,5), HW(1,1), HW(1,1), HW(0,0)); //kernels, kernel size, stride, dilation, padding
ailayer_relu_f32_t relu_layer_1       = AILAYER_RELU_F32_A();
ailayer_maxpool2d_t max_pool_layer_1  = AILAYER_MAXPOOL2D_F32_A(HW(1,2), HW(1,2), HW(0,0)); //pool size, stride, padding

ailayer_conv2d_t conv2d_layer_2       = AILAYER_CONV2D_F32_A(8, HW(1,5), HW(1,1), HW(1,1), HW(0,0));
ailayer_relu_f32_t relu_layer_2       = AILAYER_RELU_F32_A();
ailayer_maxpool2d_t max_pool_layer_2  = AILAYER_MAXPOOL2D_F32_A(HW(1,2), HW(1,2), HW(0,0));

ailayer_flatten_t flatten_layer       = AILAYER_FLATTEN_F32_A();
ailayer_dense_f32_t dense_layer       = AILAYER_DENSE_F32_A(2); //neurons
ailayer_softmax_f32_t softmax_layer   = AILAYER_SOFTMAX_F32_A();

//----------------------------OTHER DEFINITIONS----------------------
ailoss_crossentropy_f32_t ce_loss;
aimodel_t model;
aiopti_adam_f32_t adam;
aiopti_t *optimizer;
ailayer_t *x;
void *parameter_memory;
void *training_memory;

//---------COUNTERS FOR INFERENCE---------------------
uint16_t eval_count = 0;
uint16_t eval_correct = 0;
uint16_t confusion_matrix[2][2] = {{0,0}, {0,0}}; //true class on rows, prediction on cols 

//---------------STREAMED TRAINING----------------------------
#define N_TIMESTEPS 220
#define N_CHANNELS 3
#define N_VALUES (N_TIMESTEPS * N_CHANNELS) //values per gesture
#define MAX_BATCH 16 //largest batch allowed

static float batch_data[MAX_BATCH * N_VALUES]; //42kb for 16 gestures
static uint8_t batch_labels[MAX_BATCH];

//----------------GLOBALS FOR LIVE PREDICTION------------------
const int PRE_TRIGGER = 20; //samples to be stored as a buffer before each gesture. MUST BE SAME AS IN GESTURE CAPTURE
const float THRESHOLD = 0.35; //In g:s. MUST BE SAME AS IN GESTURE CAPTURE
const int COOLDOWN_MS = 1000; //cooldown between each gesture. in ms

bool live = false;
static float live_input[N_VALUES];
float ring[PRE_TRIGGER][3];
int ringIdx = 0;
bool ringFull = false;


//-------------------------DEFINE STRUCTURE OF MODEL------------------
void build_model(){
  model.input_layer = ailayer_input_f32_default(&input_layer);
  x = ailayer_conv2d_hwc_f32_default(&conv2d_layer_1, model.input_layer);
  x = ailayer_relu_f32_default(&relu_layer_1, x);
  x = ailayer_maxpool2d_hwc_f32_default(&max_pool_layer_1, x);
  x = ailayer_conv2d_hwc_f32_default(&conv2d_layer_2, x);
  x = ailayer_relu_f32_default(&relu_layer_2, x);
  x = ailayer_maxpool2d_hwc_f32_default(&max_pool_layer_2, x);
  x = ailayer_flatten_f32_default(&flatten_layer, x);
  x = ailayer_dense_f32_default(&dense_layer, x);
  x = ailayer_softmax_f32_default(&softmax_layer, x);
  model.output_layer = x;

  model.loss = ailoss_crossentropy_sparse8_f32_default(&ce_loss, model.output_layer);
  aialgo_compile_model(&model);
}



uint32_t calculate_checksum(const float sample[]){
  const uint8_t *bytes = (const uint8_t *) sample;
  uint32_t checksum = 0;
  for(int i=0; i < N_VALUES * 4; i++){
    checksum += bytes[i];
  }
  return checksum;
}


bool read_batch(uint8_t *n){
  
  if (Serial.readBytes(n, 1) != 1 || *n < 1 || *n > MAX_BATCH){
    Serial.println("ERR batch size");
    return false;
  }

  if(Serial.readBytes(batch_labels, *n) != *n){
    Serial.println("ERR labels");
    return false;
  }

  size_t expected = (size_t) *n * N_VALUES * sizeof(float); //4 * 220 * 3 * 4 = 10560
  size_t count = Serial.readBytes((char *) batch_data, expected);
  if (count != expected) {
    Serial.print("ERR data got "); Serial.print(count);
    Serial.print(" of "); Serial.println(expected);
    return false;
  }
  return true;
}

bool readSample(float s[3]){
  if (!IMU.accelerationAvailable()){
    return false;
  }
  IMU.readAcceleration(s[0], s[1], s[2]);
  return true;
}

void storeSample(const float s[3], int t){
  for (int i=0; i < 3; i++){
    live_input[t * 3 + i] = s[i] / 4.0f;
  }
}

void live_step(){
  float s[3];
  if (!readSample(s)){
    return;
  }
  float magn = sqrt(s[0] * s[0] + s[1] * s[1] + s[2] * s[2]); //magnitude of acc
  bool moving = fabs(magn - 1) > THRESHOLD;

  if (!moving || !ringFull){
    memcpy(ring[ringIdx], s, sizeof(s));
    ringIdx = (ringIdx + 1) % PRE_TRIGGER;
    if (ringIdx == 0){
      ringFull = true;
    }
    return;
  }
  digitalWrite(LED_BUILTIN, HIGH);
  for (int i=0; i < PRE_TRIGGER; i++){ //Store samples in ringbuffer
    storeSample(ring[(ringIdx + i) % PRE_TRIGGER], i);
  }
  storeSample(s, PRE_TRIGGER); //Store 20:th sample
  int n = PRE_TRIGGER + 1;
  while (n < N_TIMESTEPS){
    if (readSample(s)){
      storeSample(s, n);
      n++;
    } 
  }
  digitalWrite(LED_BUILTIN, LOW);
  
  // predict
  uint16_t in_shape[] = {1, 1, N_TIMESTEPS, N_CHANNELS};
  aitensor_t in_tensor = AITENSOR_4D_F32(in_shape, live_input);
  float output[2];
  uint16_t out_shape[] = {1, 2};
  aitensor_t out_tensor = AITENSOR_2D_F32(out_shape, output);
  aialgo_inference_model(&model, &in_tensor, &out_tensor);

  if (output[0] > output[1]) {
    Serial.print("O "); Serial.println(output[0], 2);
  } else {
    Serial.print("Z "); Serial.println(output[1], 2);
  }

  // cool down, drop stale steps
  delay(COOLDOWN_MS);
  while (readSample(s));
  ringIdx = 0;
  ringFull = false;
}

//#######################################################################################
void setup() {
  // put your setup code here, to run once:
  Serial.begin(115200);
  Serial.setTimeout(2000);
  while(!Serial);
  Serial.println("staring");
  if(!IMU.begin()){
    Serial.println("ERR failed to initialize IMU");
    while(1);
  }
  pinMode(LED_BUILTIN, OUTPUT);

  build_model();
  aialgo_print_model_structure(&model);

  //---------------allocate memory for model parameters------------------
  uint32_t parameter_memory_size = aialgo_sizeof_parameter_memory(&model);
  Serial.print(F("Required memory for parameter (Weights, Bias, ...): ")); Serial.print(parameter_memory_size); Serial.print(F(" Byte\n"));
  parameter_memory = malloc(parameter_memory_size);
  if(!parameter_memory){
    Serial.println("ERROR: cant allocate memory for model parameters");
    while(1);
  }
  //distribute the allocated memory to the trainable parameters of the model
  aialgo_distribute_parameter_memory(&model, parameter_memory, parameter_memory_size);


  //-------------------Initialize the parameters---------------------------

  //srand(42); 
  aialgo_initialize_parameters_model(&model);

  //------------------Define optimizer-------------------------

  adam = AIOPTI_ADAM_F32(0.001f, 0.9f, 0.999f, 1e-7f); //lr, beta1, beta2, epsilon. Keras defaults
  optimizer = aiopti_adam_f32_default(&adam);

  //--------------Allocate training memory-------------------

  uint32_t training_mem_size = aialgo_sizeof_training_memory(&model, optimizer);
  Serial.print(F("Required memory for training (Intermediate result, gradients, momentums): ")); Serial.print(training_mem_size); Serial.print(F(" Byte\n"));;
  training_memory = malloc(training_mem_size);
  if(!training_memory){
    Serial.println("ERROR: cant allocate memory for training");
    while(1);
  }

  //Schedule memory over the model
  aialgo_schedule_training_memory(&model, optimizer, training_memory, training_mem_size);

  aialgo_init_model_for_training(&model, optimizer);

  Serial.println("# ready");
}

//##############################################################################################
void loop() {

  if (live){ //checks if board is in live inference mode
    live_step();
    return;
  }

  if(!Serial.available()){
    return;
  }
  
  char cmd;
  uint8_t n;
  if (Serial.readBytes(&cmd, 1) != 1){
    return;
  }

  if (cmd == 'T'){ //training
    if (!read_batch(&n)){
      return;
    }
    
    //wrap as tensors
    uint16_t data_shape[] = {n, 1, N_TIMESTEPS, N_CHANNELS}; //one pixel tall 'images', three channels per timestep
    aitensor_t data_tensor = AITENSOR_4D_F32(data_shape, batch_data);
    uint16_t label_shape[] = {n, 1};
    aitensor_t label_tensor = AITENSOR_2D_U8(label_shape, batch_labels);

    //train one weight update on streamed batch
    unsigned long start = millis();
    aialgo_train_model(&model, &data_tensor, &label_tensor, optimizer, n);
    unsigned long train_ms = millis() - start;

    //loss on streamed batch after update, avg per gesture
    float loss;
    aialgo_calc_loss_model_f32(&model, &data_tensor, &label_tensor, &loss);

    Serial.print("loss: "); Serial.print(loss / n, 4);
    Serial.print(" ("); Serial.print(train_ms); Serial.println(" ms)");
    Serial.println("OK");
  }

  if (cmd == 'E'){ //evaluation (inference + confusion matrix)
    
    if (!read_batch(&n)){
      return;
    }

    //wrap input as tensor
    uint16_t data_shape[] = {n, 1, N_TIMESTEPS, N_CHANNELS}; //one pixel tall 'images'
    aitensor_t data_tensor = AITENSOR_4D_F32(data_shape, batch_data);
    //make output tensor
    float output[2 * MAX_BATCH];
    uint16_t output_shape[] = {n, 2};
    aitensor_t output_tensor = AITENSOR_2D_F32(output_shape,  output);
    //inference
    aialgo_inference_model(&model, &data_tensor, &output_tensor);

    //evaluation loop
    for (int g = 0; g < n; g++){
      uint8_t pred = output[2*g + 1] > output[2*g] ? 1 : 0;
      uint8_t truth = batch_labels[g];
      confusion_matrix[truth][pred]++;
      eval_count++;
      if (pred == truth){
        eval_correct++;
      }
    }
    Serial.println("OK");
  }

  if (cmd == 'R'){ //prints result
    float acc = eval_correct / (float)eval_count;
    Serial.print("Model test accuracy: "); Serial.println(acc, 3);

    Serial.print("O: "); Serial.print(confusion_matrix[0][0]); Serial.print(" "); Serial.println(confusion_matrix[0][1]);
    Serial.print("Z: "); Serial.print(confusion_matrix[1][0]); Serial.print(" "); Serial.println(confusion_matrix[1][1]);

    Serial.println("OK");
  }

  if (cmd == 'L'){
    live = true;
    Serial.println("# live");
  }
}
