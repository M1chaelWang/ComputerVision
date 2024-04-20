#include <opencv2/opencv.hpp>
#include <torch/script.h>
#include <torch/torch.h>
#include <iostream>
using namespace std;
using namespace cv;

struct BoxInfo {
    double x, y, w, h, confidence;
};

void face_recognition(const cv::Mat& frame, vector<Rect>& faces, torch::jit::script::Module& model, int h, int w);  // 人脸范围识别
string emotion_recognition(const cv::Mat& face, torch::jit::script::Module& model);                                 // 表情识别
vector<float> softmax(const vector<float>& logits);                                                                 // softmax转概率
double calculateIoU(const BoxInfo& box1, const BoxInfo& box2);                                                      // 计算两个框的交并比（Intersection over Union，IoU）
void nonMaximumSuppression(std::vector<BoxInfo>& boxes, double threshold);                                          // 非最大抑制算法

int main() {

    // 检查CUDA环境
    cout << "CUDA: " << torch::cuda::is_available() << endl;

    // VideoCapture cap("C:\\Users\\lilio\\Desktop\\1.mp4");
    VideoCapture cap(0);
    if (!cap.isOpened()) {
        cerr << "Error: Failed to open camera." << endl;
        return -1;
    }

    // 加载人脸检测器
    /*
    CascadeClassifier face_cascade;
    if (!face_cascade.load("D:/opencv/sources/data/haarcascades/haarcascade_frontalface_default.xml")) {
        cerr << "Error: Failed to load face cascade." << endl;
        return -1;
    }
    */

    // 加载模型
    torch::jit::script::Module model_CNN;
    torch::jit::script::Module model_YOLO;
    try {
        model_CNN = torch::jit::load("./model_CNN.pt", torch::kCUDA);
        model_YOLO = torch::jit::load("./model_YOLO.pt", torch::kCUDA);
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
        int h = frame.rows;
        int w = frame.cols;

        Mat resized_frame;
        resize(frame, resized_frame, cv::Size(640, 640));
        face_recognition(resized_frame, faces, model_YOLO, h, w);
        // face_cascade.detectMultiScale(frame, faces, 1.1, 4);

        // 在检测到的人脸周围绘制矩形
        for (const auto& face : faces) {
            Mat faceROI;
            try {
                faceROI = frame(face);
            }
            catch (exception e) {
                goto A;
            }

            // 数据预处理
            resize(faceROI, faceROI, cv::Size(96, 96));
            string emotionResult = emotion_recognition(faceROI, model_CNN);
            rectangle(frame, face, cv::Scalar(0, 255, 0), 2);
            putText(frame, emotionResult, Point(face.x, face.y - 10), FONT_HERSHEY_SIMPLEX, 0.5, Scalar(255, 255, 255), 2);
        }
        A:
            imshow("Emotion Detection", frame);

        if (waitKey(10) == 27) {
            break;
        }
    }
    

    cap.release();
    destroyAllWindows();
    return 0;
}

void face_recognition(const cv::Mat& frame, vector<Rect>& faces, torch::jit::script::Module& model, int source_h, int source_w)
{
    
    if (frame.cols != 640 || frame.rows != 640 || frame.channels() != 3) {
        cerr << "ERROR: Invalid input image size or channels.\n";
        return;
    }

    torch::Tensor input_tensor = torch::from_blob(frame.data, { 1, frame.rows, frame.cols, 3 }, torch::kByte);
    input_tensor = input_tensor.permute({ 0, 3, 1, 2 });  // 调整通道顺序
    input_tensor = input_tensor.to(torch::kFloat);
    input_tensor = input_tensor.div(255);
    input_tensor = input_tensor.to(torch::kCUDA); // 转为cuda进行计算

    // 执行推断
    vector<torch::jit::IValue> inputs;
    inputs.push_back(input_tensor);
    torch::jit::IValue output;
    
    try {
        output = model.forward(inputs);
    }
    catch (const exception& e) {
        cerr << e.what();
        return;
    }

    // 检查输出是否为元组
    auto output_tuple = output.toTuple();
    if (!output_tuple) {
        cerr << "ERROR: Model output is not a tuple.\n";
        return;
    }

    // 解析输出结果
    for (const auto& output_value : output_tuple->elements()) {
        // cout << "Output value type: " << output_value.tagKind() << endl;
        if (output_value.isTensor()) {
            auto output_tensor = output_value.toTensor().to(torch::kCPU); // 转回CPU
            try {
                auto output_data = output_tensor.accessor<float, 3>();
                
                /*
                for (int i = 0; i < output_data.size(0); i++)
                {
                    for (int j = 0; j < output_data.size(1); j++)
                    {
                        for (int k = 0; k < output_data.size(2); k++)
                        {
                            cout << output_data[i][j][k] << " ";
                        }
                        cout << endl;
                    }
                    cout << endl;
                }
                */

                for (int i = 0; i < output_data.size(0); i++)
                {
                    std::vector<BoxInfo> boxes;
                    for (int j = 0; j < output_data.size(1); j++) {
                        if (output_data[i][j][4] > 0.5)
                        {
                            double x = (output_data[i][j][0] - output_data[i][j][2] / 2) / 640 * source_w;
                            double y = (output_data[i][j][1] - output_data[i][j][3] / 2) / 640 * source_h;
                            double w = output_data[i][j][2] / 640 * source_w;
                            double h = output_data[i][j][3] / 640 * source_h;
                            double confidence = output_data[i][j][4];
                            boxes.push_back({ x, y, w, h, confidence });
                            // Rect rect(x, y, w, h);
                            // faces.push_back(rect);
                        }
                    }
                    nonMaximumSuppression(boxes, 0.5);
                    for (const auto& box : boxes) {
                        Rect rect(box.x, box.y, box.w, box.h);
                        faces.push_back(rect);
                    }
                }

            }
            catch (const exception& e) {
                cout << e.what();
            }
        }
    }
}

vector<float> softmax(const vector<float>& logits) {
    vector<float> probabilities(logits.size());
    float max_logit = *max_element(logits.begin(), logits.end());
    float sum_exp = 0.0f;
    for (size_t i = 0; i < logits.size(); i++) {
        probabilities[i] = exp(logits[i] - max_logit);
        sum_exp += probabilities[i];
    }
    for (size_t i = 0; i < probabilities.size(); i++) {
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

double calculateIoU(const BoxInfo& box1, const BoxInfo& box2)
{
    double x1 = std::max(box1.x, box2.x);
    double y1 = std::max(box1.y, box2.y);
    double x2 = std::min(box1.x + box1.w, box2.x + box2.w);
    double y2 = std::min(box1.y + box1.h, box2.y + box2.h);

    double intersection = std::max(0.0, x2 - x1) * std::max(0.0, y2 - y1);
    double area1 = box1.w * box1.h;
    double area2 = box2.w * box2.h;
    double union_area = area1 + area2 - intersection;

    if (union_area == 0.0)
        return 0.0;

    return intersection / union_area;
}

void nonMaximumSuppression(std::vector<BoxInfo>& boxes, double threshold)
{
    std::vector<BoxInfo> selected_boxes;

    // 根据置信度降序排序
    std::sort(boxes.begin(), boxes.end(), [](const BoxInfo& a, const BoxInfo& b) {
        return a.confidence > b.confidence;
        });

    // 遍历所有框
    for (const auto& box : boxes) {
        bool keep = true;

        // 检查是否与已选框有重叠
        for (const auto& selected_box : selected_boxes) {
            if (calculateIoU(box, selected_box) > threshold) {
                keep = false;
                break;
            }
        }

        // 如果没有重叠，则将当前框添加到已选框中
        if (keep) {
            selected_boxes.push_back(box);
        }
    }

    // 将结果复制回原始框列表
    boxes = selected_boxes;
}