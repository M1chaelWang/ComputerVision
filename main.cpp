#include <opencv2/opencv.hpp>
#include <torch/script.h>
#include <torch/torch.h>
using namespace std;
using namespace cv;

string emotion_recognition(const cv::Mat& face, torch::jit::script::Module& model);
vector<float> softmax(const vector<float>& logits);

int main() {

    // check environment
    cout << "CUDA: " << torch::cuda::is_available() << endl;

    VideoCapture cap("C:\\Users\\lilio\\Desktop\\1.mp4");
    if (!cap.isOpened()) {
        cerr << "Error: Failed to open camera." << endl;
        return -1;
    }

    // 加载人脸检测器
    CascadeClassifier face_cascade;
    if (!face_cascade.load("D:/opencv/sources/data/haarcascades/haarcascade_frontalface_default.xml")) {
        cerr << "Error: Failed to load face cascade." << endl;
        return -1;
    }

    // 加载模型
    torch::jit::script::Module model;
    try {
        model = torch::jit::load("./model.pt", torch::kCUDA);
    }
    catch (const c10::Error& e) {
        cerr << "Error: Failed to load the model\n";
        cerr << e.what();
        return -1;
    }
    
    while (true) {
        Mat frame;
        cap >> frame;

        if (frame.empty()) {
            cerr << "Error: Failed to capture frame." << endl;
            break;
        }

        vector<Rect> faces;
        face_cascade.detectMultiScale(frame, faces, 1.1, 4);

        // 在检测到的人脸周围绘制矩形
        for (const auto& face : faces) {
            Mat faceROI = frame(face);

            // 数据预处理
            resize(faceROI, faceROI, cv::Size(96, 96));

            string emotionResult = emotion_recognition(faceROI, model);
            rectangle(frame, face, cv::Scalar(0, 255, 0), 2);
            putText(frame, emotionResult, Point(face.x, face.y - 10), FONT_HERSHEY_SIMPLEX, 0.5, Scalar(255, 255, 255), 2);
        }

        imshow("Emotion Detection", frame);

        if (waitKey(10) == 27) {
            break;
        }
    }
    

    cap.release();
    destroyAllWindows();
    return 0;
}

vector<float> softmax(const vector<float>& logits) {
    vector<float> probabilities(logits.size());
    float max_logit = *max_element(logits.begin(), logits.end());
    float sum_exp = 0.0f;
    for (size_t i = 0; i < logits.size(); ++i) {
        probabilities[i] = exp(logits[i] - max_logit);
        sum_exp += probabilities[i];
    }
    for (size_t i = 0; i < probabilities.size(); ++i) {
        probabilities[i] /= sum_exp;
    }
    return probabilities;
}

string emotion_recognition(const cv::Mat& face, torch::jit::script::Module& model)
{
    // 检查输入图像尺寸是否正确

    if (face.cols != 96 || face.rows != 96 || face.channels() != 3) {
        cerr << "ERROR: Invalid input image size or channels.\n";
        return "ERROR";
    }

    // 将图像转换为张量并归一化
    torch::Tensor input_tensor = torch::from_blob(face.data, { 1, face.rows, face.cols, 3 }, torch::kByte);
    input_tensor = input_tensor.permute({ 0, 3, 1, 2 });  // 调整通道顺序
    input_tensor = input_tensor.to(torch::kFloat);
    input_tensor = input_tensor.div(255);
    input_tensor = input_tensor.to(torch::kCUDA); // 转为cuda进行计算

    // 执行推断
    torch::NoGradGuard no_grad;
    vector<torch::jit::IValue> inputs;
    inputs.push_back(input_tensor);
    at::Tensor output = model.forward(inputs).toTensor();
    output = output.to(torch::kCPU); // 转回cpu

    // 解析输出结果
    vector<float> outputValue(output.data_ptr<float>(), output.data_ptr<float>() + output.numel());
    vector<float> probabilities = softmax(outputValue);

    // 找到概率最高的情绪类别
    int max_index = distance(probabilities.begin(), max_element(probabilities.begin(), probabilities.end()));

    string result;
    switch (max_index)
    {
    case 0:
        result = "Anger";
        break;
    case 1:
        result = "Disgust";
        break;
    case 2:
        result = "Fear";
        break;
    case 3:
        result = "Happiness";
        break;
    case 4:
        result = "Neutral";
        break;
    case 5:
        result = "Sadness";
        break;
    case 6:
        result = "Surprise";
        break;
    default:
        return "ERROR: Invalid output index.";
    }

    float maxP = *max_element(probabilities.begin(), probabilities.end()) * 100;
    string temp = to_string(maxP);
    result += " " + temp.substr(0, temp.find(".") + 3) + "%"; // 截取两位小数
    return result;
}
