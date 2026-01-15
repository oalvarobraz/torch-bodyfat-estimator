import 'dart:convert';
import 'package:flutter/material.dart';
import 'package:http/http.dart' as http;

void main() {
  runApp(const BodyFatApp());
}

class BodyFatApp extends StatelessWidget {
  const BodyFatApp({super.key});

  @override
  Widget build(BuildContext context) {
    return MaterialApp(
      title: 'Calculadora de Gordura Corporal IA',
      debugShowCheckedModeBanner: false,
      theme: ThemeData(
        scaffoldBackgroundColor: Colors.white,
        primaryColor: const Color(0xFF0057FF), // Azul Royal
        colorScheme: ColorScheme.fromSeed(
          seedColor: const Color(0xFF0057FF),
          secondary: const Color(0xFF2ED3AE), // Verde Menta
        ),
        textTheme: const TextTheme(
          titleLarge: TextStyle(fontSize: 26, fontWeight: FontWeight.bold),
          bodyLarge: TextStyle(fontSize: 18),
          bodyMedium: TextStyle(fontSize: 16),
        ),
        useMaterial3: true,
      ),
      home: const BodyFatHomePage(),
    );
  }
}

class BodyFatHomePage extends StatefulWidget {
  const BodyFatHomePage({super.key});

  @override
  State<BodyFatHomePage> createState() => _BodyFatHomePageState();
}

class _BodyFatHomePageState extends State<BodyFatHomePage> {
  final _formKey = GlobalKey<FormState>();

  final TextEditingController weightController = TextEditingController();
  final TextEditingController heightController = TextEditingController();
  final TextEditingController waistController = TextEditingController();
  final TextEditingController armController = TextEditingController();
  final TextEditingController ageController = TextEditingController();

  int gender = 0; // 0 = Homem, 1 = Mulher
  bool isLoading = false;

  double? result;
  String? healthClassification;

  Future<void> calculateBodyFat() async {
    if (!_formKey.currentState!.validate()) return;

    setState(() {
      isLoading = true;
      result = null;
      healthClassification = null;
    });

    try {
      final payload = {
        "weight": double.parse(weightController.text),
        "height": double.parse(heightController.text),
        "waist": double.parse(waistController.text),
        "arm": double.parse(armController.text),
        "age": double.parse(ageController.text),
        "gender": gender,
      };

      final response = await http.post(
        Uri.parse('http://192.168.1.15:8000/predict'),
        headers: {"Content-Type": "application/json"},
        body: jsonEncode(payload),
      );

      if (response.statusCode == 200) {
        final data = jsonDecode(response.body);

        setState(() {
          result = data["body_fat_percentage"];
          healthClassification = data["health_classification"];
        });
      } else {
        throw Exception("Erro ao calcular");
      }
    } catch (e) {
      ScaffoldMessenger.of(context).showSnackBar(
        const SnackBar(
          backgroundColor: Colors.red,
          content: Text("Erro ao conectar com a IA. Tente novamente."),
        ),
      );
    } finally {
      setState(() {
        isLoading = false;
      });
    }
  }

  Widget buildInput(String label, TextEditingController controller) {
    return Padding(
      padding: const EdgeInsets.symmetric(vertical: 8),
      child: TextFormField(
        controller: controller,
        keyboardType: TextInputType.number,
        style: const TextStyle(fontSize: 18),
        decoration: InputDecoration(
          labelText: label,
          border: OutlineInputBorder(borderRadius: BorderRadius.circular(12)),
        ),
        validator: (value) {
          if (value == null || value.isEmpty) {
            return "Campo obrigatório";
          }
          return null;
        },
      ),
    );
  }

  Widget buildResultCard() {
    if (result == null) return const SizedBox();

    return Card(
      elevation: 6,
      margin: const EdgeInsets.symmetric(vertical: 24),
      shape: RoundedRectangleBorder(borderRadius: BorderRadius.circular(20)),
      child: Padding(
        padding: const EdgeInsets.all(24),
        child: Column(
          children: [
            const Text(
              "Resultado da IA",
              style: TextStyle(fontSize: 22, fontWeight: FontWeight.bold),
            ),
            const SizedBox(height: 16),
            Text(
              "${result!.toStringAsFixed(2)}%",
              style: const TextStyle(
                fontSize: 48,
                fontWeight: FontWeight.bold,
                color: Color(0xFF2ED3AE),
              ),
            ),
            const SizedBox(height: 12),
            Text(
              healthClassification ?? "",
              style: const TextStyle(fontSize: 20),
            ),
          ],
        ),
      ),
    );
  }

  @override
  Widget build(BuildContext context) {
    return Scaffold(
      appBar: AppBar(
        title: const Text("Calculadora de Gordura Corporal IA"),
        centerTitle: true,
      ),
      body: SingleChildScrollView(
        padding: const EdgeInsets.all(24),
        child: Form(
          key: _formKey,
          child: Column(
            children: [
              buildInput("Peso (kg)", weightController),
              buildInput("Altura (cm)", heightController),
              buildInput("Cintura (cm)", waistController),
              buildInput("Braço (cm)", armController),
              buildInput("Idade (anos)", ageController),

              const SizedBox(height: 12),

              Row(
                mainAxisAlignment: MainAxisAlignment.center,
                children: [
                  const Text("Gênero:", style: TextStyle(fontSize: 18)),
                  const SizedBox(width: 16),
                  ChoiceChip(
                    label: const Text("Masculino"),
                    selected: gender == 0,
                    onSelected: (_) => setState(() => gender = 0),
                  ),
                  const SizedBox(width: 12),
                  ChoiceChip(
                    label: const Text("Feminino"),
                    selected: gender == 1,
                    onSelected: (_) => setState(() => gender = 1),
                  ),
                ],
              ),

              const SizedBox(height: 32),

              SizedBox(
                width: double.infinity,
                height: 56,
                child: ElevatedButton(
                  onPressed: isLoading ? null : calculateBodyFat,
                  style: ElevatedButton.styleFrom(
                    backgroundColor: const Color(0xFF0057FF),
                    shape: RoundedRectangleBorder(
                      borderRadius: BorderRadius.circular(16),
                    ),
                  ),
                  child: isLoading
                      ? const CircularProgressIndicator(color: Colors.white)
                      : const Text(
                          "Calcular com IA",
                          style: TextStyle(fontSize: 20, color: Colors.white),
                        ),
                ),
              ),

              buildResultCard(),
            ],
          ),
        ),
      ),
    );
  }
}
