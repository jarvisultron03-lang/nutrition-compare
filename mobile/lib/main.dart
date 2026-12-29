import 'dart:convert';
import 'dart:io';

import 'package:camera/camera.dart';
import 'package:flutter/material.dart';
import 'package:http/http.dart' as http;

const apiBaseUrl = String.fromEnvironment(
  'API_BASE_URL',
  defaultValue: 'http://10.0.2.2:8000',
);

const europeanMarkets = <String, String>{
  'AT': 'Austria',
  'BE': 'Belgium',
  'BG': 'Bulgaria',
  'HR': 'Croatia',
  'CY': 'Cyprus',
  'CZ': 'Czechia',
  'DK': 'Denmark',
  'EE': 'Estonia',
  'FI': 'Finland',
  'FR': 'France',
  'DE': 'Germany',
  'GR': 'Greece',
  'HU': 'Hungary',
  'IS': 'Iceland',
  'IE': 'Ireland',
  'IT': 'Italy',
  'LV': 'Latvia',
  'LI': 'Liechtenstein',
  'LT': 'Lithuania',
  'LU': 'Luxembourg',
  'MT': 'Malta',
  'NL': 'Netherlands',
  'NO': 'Norway',
  'PL': 'Poland',
  'PT': 'Portugal',
  'RO': 'Romania',
  'SK': 'Slovakia',
  'SI': 'Slovenia',
  'ES': 'Spain',
  'SE': 'Sweden',
  'CH': 'Switzerland',
  'GB': 'United Kingdom',
  'AL': 'Albania',
  'AD': 'Andorra',
  'BA': 'Bosnia and Herzegovina',
  'FO': 'Faroe Islands',
  'GI': 'Gibraltar',
  'GG': 'Guernsey',
  'JE': 'Jersey',
  'IM': 'Isle of Man',
  'XK': 'Kosovo',
  'MK': 'North Macedonia',
  'MD': 'Moldova',
  'MC': 'Monaco',
  'ME': 'Montenegro',
  'SM': 'San Marino',
  'RS': 'Serbia',
  'TR': 'Turkey',
  'UA': 'Ukraine',
  'VA': 'Vatican City',
};

Future<void> main() async {
  WidgetsFlutterBinding.ensureInitialized();
  runApp(const NutritionApp());
}

class NutritionApp extends StatelessWidget {
  const NutritionApp({super.key});

  @override
  Widget build(BuildContext context) => MaterialApp(
        title: 'Nutrition Compare',
        theme: ThemeData(
          colorScheme: ColorScheme.fromSeed(seedColor: const Color(0xFF176B57)),
          useMaterial3: true,
          scaffoldBackgroundColor: const Color(0xFFF7F8F6),
        ),
        home: const ProductScreen(),
      );
}

class ProductScreen extends StatefulWidget {
  const ProductScreen({super.key});

  @override
  State<ProductScreen> createState() => _ProductScreenState();
}

class _ProductScreenState extends State<ProductScreen> {
  final _name = TextEditingController();
  final _brand = TextEditingController();
  final _country = TextEditingController();
  final Set<String> _markets = {};
  bool _allMarkets = true;
  bool _busy = false;
  String? _error;
  CameraController? _camera;
  XFile? _captured;
  Map<String, dynamic>? _scan;
  Map<String, dynamic>? _comparison;

  @override
  void dispose() {
    _name.dispose();
    _brand.dispose();
    _country.dispose();
    _camera?.dispose();
    super.dispose();
  }

  Future<void> _openCamera() async {
    try {
      final cameras = await availableCameras();
      if (cameras.isEmpty) {
        throw Exception('No camera was found on this device.');
      }
      final controller = CameraController(
        cameras.first,
        ResolutionPreset.high,
        enableAudio: false,
      );
      await controller.initialize();
      if (!mounted) {
        await controller.dispose();
        return;
      }
      setState(() {
        _camera = controller;
        _captured = null;
        _error = null;
      });
      await Navigator.of(context).push(
        MaterialPageRoute<void>(
            builder: (_) => _CameraScreen(
                  controller: controller,
                  onCapture: (image) => setState(() => _captured = image),
                )),
      );
      await controller.dispose();
      if (mounted) {
        setState(() {
          if (identical(_camera, controller)) _camera = null;
        });
      }
    } on CameraException catch (error) {
      setState(
          () => _error = 'Camera error: ${error.description ?? error.code}');
    } catch (error) {
      setState(() => _error = error.toString());
    }
  }

  Future<void> _submit() async {
    if (_name.text.trim().isEmpty || _captured == null) {
      setState(() =>
          _error = 'Enter the product name and capture its nutrition label.');
      return;
    }
    if (!_allMarkets && _markets.isEmpty) {
      setState(() => _error =
          'Select at least one European market or enable all markets.');
      return;
    }
    setState(() {
      _busy = true;
      _error = null;
      _scan = null;
      _comparison = null;
    });
    try {
      final scanUri = Uri.parse('$apiBaseUrl/api/v1/scan');
      final scanRequest = http.MultipartRequest('POST', scanUri)
        ..files.add(await http.MultipartFile.fromPath('file', _captured!.path));
      final streamed =
          await scanRequest.send().timeout(const Duration(minutes: 3));
      final scanResponse = await http.Response.fromStream(streamed);
      if (scanResponse.statusCode != 200) {
        throw Exception(_detail(scanResponse.body, 'Label scanning failed'));
      }
      final scan = jsonDecode(scanResponse.body) as Map<String, dynamic>;
      if (scan['status'] != 'completed' || scan['extraction'] == null) {
        throw Exception(_scanStatusMessage(scan['status'] as String?));
      }
      if (!mounted) return;
      setState(() => _scan = scan);

      final compareResponse = await http
          .post(
            Uri.parse('$apiBaseUrl/api/v1/compare'),
            headers: {'Content-Type': 'application/json'},
            body: jsonEncode({
              'product_name': _name.text.trim(),
              'brand': _brand.text.trim().isEmpty ? null : _brand.text.trim(),
              'product_country':
                  _country.text.trim().isEmpty ? null : _country.text.trim(),
              'countries': _allMarkets ? <String>[] : _markets.toList(),
              'extraction': scan['extraction'],
            }),
          )
          .timeout(const Duration(seconds: 45));
      if (compareResponse.statusCode != 200) {
        throw Exception(
            _detail(compareResponse.body, 'Product comparison failed'));
      }
      if (!mounted) return;
      setState(() => _comparison =
          jsonDecode(compareResponse.body) as Map<String, dynamic>);
    } on SocketException {
      setState(() => _error =
          'Cannot reach the backend. Check the API address and network connection.');
    } catch (error) {
      setState(() => _error = error.toString().replaceFirst('Exception: ', ''));
    } finally {
      if (mounted) setState(() => _busy = false);
    }
  }

  String _detail(String body, String fallback) {
    try {
      final decoded = jsonDecode(body) as Map<String, dynamic>;
      return decoded['detail']?.toString() ?? fallback;
    } catch (_) {
      return fallback;
    }
  }

  String _scanStatusMessage(String? status) => switch (status) {
        'no_detection' =>
          'No nutrition label was detected. Retake the photo with the full panel visible.',
        'ambiguous_detection' =>
          'More than one nutrition panel was detected. Capture one panel at a time.',
        'ocr_completed' =>
          'OCR succeeded, but structured extraction is not configured. Configure Gemini or OpenAI on the backend.',
        _ => 'The label could not be processed.',
      };

  @override
  Widget build(BuildContext context) {
    final hasImage = _captured != null;
    return Scaffold(
      appBar: AppBar(title: const Text('Nutrition Compare')),
      body: ListView(
        padding: const EdgeInsets.all(18),
        children: [
          const Text('Compare your product',
              style: TextStyle(fontSize: 25, fontWeight: FontWeight.bold)),
          const SizedBox(height: 6),
          const Text(
              'Scan its nutrition label and find similar products across Europe.'),
          const SizedBox(height: 22),
          TextField(
              controller: _name,
              decoration: const InputDecoration(
                  labelText: 'Product name *', border: OutlineInputBorder())),
          const SizedBox(height: 12),
          TextField(
              controller: _brand,
              decoration: const InputDecoration(
                  labelText: 'Brand (optional)', border: OutlineInputBorder())),
          const SizedBox(height: 12),
          TextField(
              controller: _country,
              decoration: const InputDecoration(
                  labelText: 'Product country (optional)',
                  border: OutlineInputBorder())),
          const SizedBox(height: 22),
          const Text('European markets',
              style: TextStyle(fontWeight: FontWeight.w600, fontSize: 17)),
          SwitchListTile(
            contentPadding: EdgeInsets.zero,
            title: const Text('Search all available European markets'),
            value: _allMarkets,
            onChanged: (value) => setState(() => _allMarkets = value),
          ),
          if (!_allMarkets)
            OutlinedButton.icon(
              onPressed: _chooseMarkets,
              icon: const Icon(Icons.public),
              label: Text(_markets.isEmpty
                  ? 'Choose countries'
                  : '${_markets.length} countries selected'),
            ),
          const SizedBox(height: 20),
          if (hasImage) ...[
            ClipRRect(
                borderRadius: BorderRadius.circular(14),
                child: Image.file(File(_captured!.path),
                    height: 210, fit: BoxFit.contain)),
            const SizedBox(height: 8),
            Row(children: [
              const Expanded(child: Text('Label photo ready')),
              TextButton(onPressed: _openCamera, child: const Text('Retake')),
            ]),
          ] else
            OutlinedButton.icon(
              onPressed: _busy ? null : _openCamera,
              icon: const Icon(Icons.camera_alt_outlined),
              label: const Text('Open camera and capture label'),
              style: OutlinedButton.styleFrom(
                  minimumSize: const Size.fromHeight(54)),
            ),
          const SizedBox(height: 18),
          FilledButton.icon(
            onPressed: _busy ? null : _submit,
            icon: _busy
                ? const SizedBox(
                    width: 18,
                    height: 18,
                    child: CircularProgressIndicator(strokeWidth: 2))
                : const Icon(Icons.compare_arrows),
            label: Text(_busy ? 'Scanning and comparing…' : 'Scan and compare'),
            style:
                FilledButton.styleFrom(minimumSize: const Size.fromHeight(54)),
          ),
          if (_error != null) ...[
            const SizedBox(height: 14),
            Material(
                color: Colors.red.shade50,
                borderRadius: BorderRadius.circular(12),
                child: Padding(
                    padding: const EdgeInsets.all(12),
                    child: Text(_error!,
                        style: TextStyle(color: Colors.red.shade900)))),
          ],
          if (_scan != null) ...[
            const SizedBox(height: 26),
            const Text('Extracted nutrition',
                style: TextStyle(fontSize: 20, fontWeight: FontWeight.bold)),
            _NutritionTable(
                extraction: _scan!['extraction'] as Map<String, dynamic>),
          ],
          if (_comparison != null) ...[
            const SizedBox(height: 26),
            Text('European alternatives (${_comparison!['result_count']})',
                style:
                    const TextStyle(fontSize: 20, fontWeight: FontWeight.bold)),
            ...((_comparison!['alternatives'] as List<dynamic>).map((item) =>
                _AlternativeCard(item: item as Map<String, dynamic>))),
            ...((_comparison!['warnings'] as List<dynamic>).map((warning) =>
                Padding(
                    padding: const EdgeInsets.only(top: 8),
                    child: Text('Note: $warning')))),
          ],
        ],
      ),
    );
  }

  Future<void> _chooseMarkets() async {
    final selection = Set<String>.from(_markets);

    await showModalBottomSheet<void>(
      context: context,
      isScrollControlled: true,
      builder: (sheetContext) => StatefulBuilder(
        builder: (context, setSheetState) => SafeArea(
          child: SizedBox(
            height: MediaQuery.of(context).size.height * .75,
            child: Column(
              children: [
                Padding(
                  padding: const EdgeInsets.all(16),
                  child: Row(
                    children: [
                      const Expanded(
                        child: Text(
                          'Select markets',
                          style: TextStyle(
                            fontSize: 19,
                            fontWeight: FontWeight.bold,
                          ),
                        ),
                      ),
                      TextButton(
                        onPressed: () => setSheetState(
                          () => selection.add('GB'),
                        ),
                        child: const Text('Include UK'),
                      ),
                    ],
                  ),
                ),
                Expanded(
                  child: ListView(
                    children: europeanMarkets.entries.map((entry) {
                      return CheckboxListTile(
                        title: Text(entry.value),
                        value: selection.contains(entry.key),
                        onChanged: (value) {
                          setSheetState(() {
                            if (value == true) {
                              selection.add(entry.key);
                            } else {
                              selection.remove(entry.key);
                            }
                          });
                        },
                      );
                    }).toList(),
                  ),
                ),
                Padding(
                  padding: const EdgeInsets.all(12),
                  child: FilledButton(
                    onPressed: () {
                      setState(() {
                        _markets
                          ..clear()
                          ..addAll(selection);
                        _allMarkets = false;
                      });
                      Navigator.pop(sheetContext);
                    },
                    child: const Text('Apply markets'),
                  ),
                ),
              ],
            ),
          ),
        ),
      ),
    );
  }
}

class _CameraScreen extends StatefulWidget {
  const _CameraScreen({required this.controller, required this.onCapture});
  final CameraController controller;
  final ValueChanged<XFile> onCapture;

  @override
  State<_CameraScreen> createState() => _CameraScreenState();
}

class _CameraScreenState extends State<_CameraScreen> {
  XFile? image;
  bool taking = false;

  Future<void> capture() async {
    if (taking) return;
    setState(() => taking = true);
    try {
      final file = await widget.controller.takePicture();
      if (mounted) setState(() => image = file);
    } catch (error) {
      if (mounted) {
        ScaffoldMessenger.of(context)
            .showSnackBar(SnackBar(content: Text('Capture failed: $error')));
      }
    } finally {
      if (mounted) setState(() => taking = false);
    }
  }

  @override
  Widget build(BuildContext context) => Scaffold(
        appBar: AppBar(title: const Text('Capture nutrition label')),
        body: Column(children: [
          Expanded(
              child: image == null
                  ? CameraPreview(widget.controller)
                  : Image.file(File(image!.path),
                      fit: BoxFit.contain, width: double.infinity)),
          Padding(
              padding: const EdgeInsets.all(18),
              child: Row(children: [
                if (image != null)
                  OutlinedButton(
                      onPressed: () => setState(() => image = null),
                      child: const Text('Retake')),
                const Spacer(),
                if (image == null)
                  FilledButton.icon(
                      onPressed: taking ? null : capture,
                      icon: const Icon(Icons.camera),
                      label: const Text('Capture'))
                else
                  FilledButton.icon(
                      onPressed: () {
                        widget.onCapture(image!);
                        Navigator.pop(context);
                      },
                      icon: const Icon(Icons.check),
                      label: const Text('Use photo')),
              ])),
        ]),
      );
}

class _NutritionTable extends StatelessWidget {
  const _NutritionTable({required this.extraction});
  final Map<String, dynamic> extraction;

  @override
  Widget build(BuildContext context) {
    final nutrients = (extraction['nutrients'] as List<dynamic>? ?? []);
    return Card(
        child: Column(
            children: nutrients.map((raw) {
      final item = raw as Map<String, dynamic>;
      final basis = item['basis'] as Map<String, dynamic>? ?? {};
      final value = item['value'];
      final display = value == null
          ? 'Unavailable / uncertain'
          : '$value ${item['unit'] ?? ''}';
      return ListTile(
        dense: true,
        title: Text(item['original_name']?.toString() ??
            item['normalized_name']?.toString() ??
            'Nutrient'),
        subtitle: Text(
            '${basis['type'] ?? 'Basis unknown'} · ${item['status'] ?? 'unknown'}'),
        trailing:
            Text(display, style: const TextStyle(fontWeight: FontWeight.w600)),
      );
    }).toList()));
  }
}

class _AlternativeCard extends StatelessWidget {
  const _AlternativeCard({required this.item});
  final Map<String, dynamic> item;

  @override
  Widget build(BuildContext context) {
    final nutrients =
        item['nutrient_comparison'] as Map<String, dynamic>? ?? {};
    return Card(
      margin: const EdgeInsets.only(top: 12),
      child: Padding(
          padding: const EdgeInsets.all(14),
          child:
              Column(crossAxisAlignment: CrossAxisAlignment.start, children: [
            if (item['image_url'] != null)
              Image.network(item['image_url'] as String,
                  height: 110,
                  width: double.infinity,
                  fit: BoxFit.contain,
                  errorBuilder: (_, __, ___) => const SizedBox.shrink()),
            Text(item['product_name']?.toString() ?? 'Unnamed product',
                style:
                    const TextStyle(fontSize: 17, fontWeight: FontWeight.bold)),
            Text(
                '${item['brands'] ?? 'Brand unavailable'} · ${item['countries'] ?? 'Market unavailable'}'),
            const SizedBox(height: 6),
            Chip(
                label: Text(item['match_type'] == 'exact_match'
                    ? 'Exact match'
                    : 'Similar alternative')),
            Text(item['selection_reason']?.toString() ?? ''),
            const Divider(),
            ...nutrients.entries.map((entry) {
              final value = entry.value as Map<String, dynamic>;
              final target = value['target_value'];
              final alternative = value['alternative_value'];
              final diff = value['absolute_difference'];
              final pct = value['percentage_difference'];
              final description = value['available'] == true
                  ? 'Target $target · Alternative $alternative · Δ $diff (${pct == null ? 'n/a' : '${(pct as num).toStringAsFixed(1)}%'})'
                  : 'Not comparable — data missing or basis differs';
              return Padding(
                  padding: const EdgeInsets.symmetric(vertical: 3),
                  child: Row(children: [
                    Expanded(child: Text(entry.key.replaceAll('_', ' '))),
                    Expanded(
                        flex: 2,
                        child: Text(description,
                            textAlign: TextAlign.end,
                            style: const TextStyle(fontSize: 12)))
                  ]));
            }),
          ])),
    );
  }
}
