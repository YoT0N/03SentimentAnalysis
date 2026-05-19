using Microsoft.ML;
using Microsoft.ML.Data;
using SentimentAnalysis;
using static Microsoft.ML.DataOperationsCatalog;

Console.OutputEncoding = System.Text.Encoding.UTF8;
Console.InputEncoding = System.Text.Encoding.UTF8;

PrintSeparator();
Console.WriteLine("      АНАЛІЗ ТОНАЛЬНОСТІ ВІДГУКІВ");
Console.WriteLine("  Бінарна класифікація на основі ML.NET");
PrintSeparator();

string _dataPath = Path.Combine(AppContext.BaseDirectory, "Data", "yelp_labelled.txt");

if (!File.Exists(_dataPath))
{
    Console.ForegroundColor = ConsoleColor.Red;
    Console.WriteLine($"\n  Файл датасету не знайдено: {_dataPath}");
    Console.WriteLine("    Завантажте yelp_labelled.txt і покладіть його у папку Data/");
    Console.ResetColor();
    Console.WriteLine("\nНатисніть будь-яку клавішу для виходу...");
    Console.ReadKey();
    return;
}


MLContext mlContext = new MLContext(seed: 0);

Console.WriteLine("\n  Завантаження та розбиття датасету...");
TrainTestData splitDataView = LoadData(mlContext);

Console.ForegroundColor = ConsoleColor.Green;
Console.WriteLine("✔  Датасет успішно завантажено.");
Console.ResetColor();

Console.WriteLine("\n  Побудова та навчання моделі...");
ITransformer model = BuildAndTrainModel(mlContext, splitDataView.TrainSet);

EvaluateModel(mlContext, model, splitDataView.TestSet);

UseSingleLinePrediction(mlContext, model);

UseBatchPrediction(mlContext, model);

RunInteractiveMode(mlContext, model);

PrintSeparator();
Console.WriteLine("  Роботу завершено. Дякуємо за використання!");
PrintSeparator();


TrainTestData LoadData(MLContext mlContext)
{
    IDataView dataView = mlContext.Data.LoadFromTextFile<SentimentData>(
        _dataPath, hasHeader: false);

    TrainTestData splitDataView = mlContext.Data.TrainTestSplit(
        dataView, testFraction: 0.2);

    return splitDataView;
}

ITransformer BuildAndTrainModel(MLContext mlContext, IDataView splitTrainSet)
{
    PrintSeparator('─');
    Console.WriteLine("  КРОК 1: Побудова та навчання моделі");
    PrintSeparator('─');

    var estimator = mlContext.Transforms.Text
        .FeaturizeText(
            outputColumnName: "Features",
            inputColumnName: nameof(SentimentData.SentimentText))
        .Append(mlContext.BinaryClassification.Trainers.SdcaLogisticRegression(
            labelColumnName: "Label",
            featureColumnName: "Features"));

    Console.WriteLine("  Навчання моделі...");
    var model = estimator.Fit(splitTrainSet);

    Console.ForegroundColor = ConsoleColor.Green;
    Console.WriteLine("✔  Модель успішно навчена!");
    Console.ResetColor();

    return model;
}

void EvaluateModel(MLContext mlContext, ITransformer model, IDataView splitTestSet)
{
    PrintSeparator('─');
    Console.WriteLine("  КРОК 2: Оцінювання якості моделі");
    PrintSeparator('─');

    IDataView predictions = model.Transform(splitTestSet);

    CalibratedBinaryClassificationMetrics metrics =
        mlContext.BinaryClassification.Evaluate(predictions, "Label");

    Console.WriteLine($"\n     Метрики якості:");
    Console.WriteLine($"      Точність (Accuracy)   : {metrics.Accuracy:P2}");
    Console.WriteLine($"      AUC (ROC Curve)       : {metrics.AreaUnderRocCurve:P2}");
    Console.WriteLine($"      F1-Score              : {metrics.F1Score:P2}");

    Console.Write("\n  Загальна оцінка: ");
    double avg = (metrics.Accuracy + metrics.AreaUnderRocCurve + metrics.F1Score) / 3.0;
    if (avg >= 0.85)
    {
        Console.ForegroundColor = ConsoleColor.Green;
        Console.WriteLine("ВІДМІННО");
    }
    else if (avg >= 0.70)
    {
        Console.ForegroundColor = ConsoleColor.Yellow;
        Console.WriteLine("ЗАДОВІЛЬНО");
    }
    else
    {
        Console.ForegroundColor = ConsoleColor.Red;
        Console.WriteLine("ПОТРЕБУЄ ВДОСКОНАЛЕННЯ");
    }
    Console.ResetColor();
}

void UseSingleLinePrediction(MLContext mlContext, ITransformer model)
{
    PrintSeparator('─');
    Console.WriteLine("  КРОК 3: Прогноз для одного прикладу");
    PrintSeparator('─');

    PredictionEngine<SentimentData, SentimentPrediction> predictionEngine =
        mlContext.Model.CreatePredictionEngine<SentimentData, SentimentPrediction>(model);

    SentimentData sampleStatement = new SentimentData
    {
        SentimentText = "This was a very bad steak"
    };

    var result = predictionEngine.Predict(sampleStatement);
    PrintPrediction(result);
}

void UseBatchPrediction(MLContext mlContext, ITransformer model)
{
    PrintSeparator('─');
    Console.WriteLine("  КРОК 4: Прогноз для кількох прикладів (пакет)");
    PrintSeparator('─');

    IEnumerable<SentimentData> sentiments = new[]
    {
        new SentimentData { SentimentText = "This was a horrible meal"   },
        new SentimentData { SentimentText = "I love this spaghetti."     },
        new SentimentData { SentimentText = "The service was excellent." },
        new SentimentData { SentimentText = "Terrible experience, never coming back." },
        new SentimentData { SentimentText = "Great food and atmosphere!" },
    };

    IDataView batchComments = mlContext.Data.LoadFromEnumerable(sentiments);
    IDataView predictions = model.Transform(batchComments);

    IEnumerable<SentimentPrediction> predictedResults =
        mlContext.Data.CreateEnumerable<SentimentPrediction>(
            predictions, reuseRowObject: false);

    Console.WriteLine();
    foreach (var prediction in predictedResults)
        PrintPrediction(prediction);
}

void RunInteractiveMode(MLContext mlContext, ITransformer model)
{
    PrintSeparator('─');
    Console.WriteLine("  КРОК 5: Інтерактивний режим — введіть власний текст");
    PrintSeparator('─');

    PredictionEngine<SentimentData, SentimentPrediction> predictionEngine =
        mlContext.Model.CreatePredictionEngine<SentimentData, SentimentPrediction>(model);

    Console.WriteLine("  (введіть 'вихід' або 'exit' для завершення)\n");

    while (true)
    {
        Console.ForegroundColor = ConsoleColor.Cyan;
        Console.Write("  Введіть відгук англійською: ");
        Console.ResetColor();

        string? input = Console.ReadLine()?.Trim();

        if (string.IsNullOrWhiteSpace(input) ||
            input.Equals("вихід", StringComparison.OrdinalIgnoreCase) ||
            input.Equals("exit", StringComparison.OrdinalIgnoreCase))
        {
            Console.WriteLine("  ↩  Вихід з інтерактивного режиму.");
            break;
        }

        var result = predictionEngine.Predict(new SentimentData { SentimentText = input });
        PrintPrediction(result);
        Console.WriteLine();
    }
}

void PrintPrediction(SentimentPrediction result)
{
    bool isPositive = result.Prediction;
    string label = isPositive ? "ПОЗИТИВНИЙ" : "НЕГАТИВНИЙ";

    Console.ForegroundColor = isPositive ? ConsoleColor.Green : ConsoleColor.Red;
    Console.Write($"  [{label}]  ");
    Console.ResetColor();
    Console.Write($"«{result.SentimentText}»");
    Console.WriteLine($"  (ймовірність: {result.Probability:P1})");
}

void PrintSeparator(char ch = '═')
{
    Console.WriteLine(new string(ch, 60));
}