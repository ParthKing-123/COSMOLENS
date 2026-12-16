import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:go_router/go_router.dart';

import '../../core/constants/app_constants.dart';
import '../../core/theme/cosmo_theme.dart';
import '../../models/cosmo_models.dart';
import '../../providers/app_providers.dart';
import '../../services/upload_service.dart';

class UploadScreen extends ConsumerStatefulWidget {
  final String initialMode;
  const UploadScreen({super.key, this.initialMode = 'single'});

  @override
  ConsumerState<UploadScreen> createState() => _UploadScreenState();
}

class _UploadScreenState extends ConsumerState<UploadScreen> {
  late String _mode;
  String? _folderName;
  final List<LocalSelectedFile> _scienceFiles = [];
  final List<LocalSelectedFile> _unsupportedFiles = [];
  final List<LocalSelectedFile> _calibrationFiles = [];

  final _projectNameCtrl = TextEditingController();
  final _targetHintCtrl = TextEditingController();

  String _preference = 'auto';
  double _denoiseStrength = 0.35;
  double _bgStrength = 0.70;
  String _modelPref = 'auto';
  bool _enablePlateSolving = true;
  bool _preserveLinearFits = true;

  bool _uploading = false;
  UploadProgressState? _uploadProgress;
  String? _errorText;

  @override
  void initState() {
    super.initState();
    _mode = widget.initialMode == 'folder' ? 'folder' : 'single';
    _preference = ref.read(appSettingsProvider).defaultMode;
  }

  @override
  void dispose() {
    _projectNameCtrl.dispose();
    _targetHintCtrl.dispose();
    super.dispose();
  }

  Future<void> _pickSingle() async {
    setState(() => _errorText = null);
    final file = await ref.read(filePickerServiceProvider).pickSingleImage();
    if (file == null) return;
    if (!file.supported) {
      setState(() => _errorText = 'Unsupported format (${file.name}). Select JPG, PNG, FIT, FITS, or FTS.');
      return;
    }
    setState(() {
      _scienceFiles
        ..clear()
        ..add(file);
      _unsupportedFiles.clear();
      _folderName = null;
      if (_projectNameCtrl.text.trim().isEmpty) {
        _projectNameCtrl.text = file.name.replaceAll(RegExp(r'\.[^.]+$'), '');
      }
    });
  }

  Future<void> _pickFolder() async {
    setState(() => _errorText = null);
    try {
      final res = await ref.read(filePickerServiceProvider).pickFolder();
      if (res == null) return;
      setState(() {
        _folderName = res.folderName;
        _scienceFiles
          ..clear()
          ..addAll(res.supportedFiles);
        _unsupportedFiles
          ..clear()
          ..addAll(res.unsupportedFiles);
        if (_projectNameCtrl.text.trim().isEmpty) {
          _projectNameCtrl.text = res.folderName;
        }
      });
    } catch (e) {
      setState(() => _errorText = 'Folder picker unavailable ($e). Use Multiple Files or ZIP fallback below.');
    }
  }

  Future<void> _pickMultiFallback() async {
    final res = await ref.read(filePickerServiceProvider).pickMultipleFilesFallback();
    if (res == null) return;
    setState(() {
      _folderName = res.folderName;
      _scienceFiles
        ..clear()
        ..addAll(res.supportedFiles);
      _unsupportedFiles
        ..clear()
        ..addAll(res.unsupportedFiles);
    });
  }

  Future<void> _pickZipFallback() async {
    final zip = await ref.read(filePickerServiceProvider).pickZipFallback();
    if (zip == null) return;
    setState(() {
      _folderName = zip.name;
      _scienceFiles
        ..clear()
        ..add(zip);
      _unsupportedFiles.clear();
    });
  }

  Future<void> _pickCalibrationFile(String role) async {
    final f = await ref.read(filePickerServiceProvider).pickSingleImage(role: role);
    if (f == null || !f.supported) return;
    setState(() => _calibrationFiles.add(f));
  }

  Future<void> _pickCalibrationFolder() async {
    final res = await ref.read(filePickerServiceProvider).pickFolder(role: 'auto');
    if (res == null) return;
    setState(() => _calibrationFiles.addAll(res.supportedFiles));
  }

  Future<void> _uploadAndAnalyze() async {
    if (_scienceFiles.isEmpty) {
      setState(() => _errorText = 'Please select at least one astronomical image.');
      return;
    }

    final name = _projectNameCtrl.text.trim().isNotEmpty
        ? _projectNameCtrl.text.trim()
        : (_folderName ?? _scienceFiles.first.name);

    setState(() {
      _uploading = true;
      _errorText = null;
      _uploadProgress = null;
    });

    try {
      final api = ref.read(apiServiceProvider);
      final uploader = ref.read(uploadServiceProvider);

      final proj = await api.createProject(
        name: name,
        inputMode: _mode,
        targetHint: _targetHintCtrl.text.trim(),
        processingPreference: _preference,
      );

      final allToUpload = [..._scienceFiles, ..._calibrationFiles];
      await uploader.uploadFiles(
        projectId: proj.projectId,
        files: allToUpload,
        onProgress: (p) {
          if (mounted) setState(() => _uploadProgress = p);
        },
      );

      await api.analyzeProject(proj.projectId);
      ref.read(projectsProvider.notifier).refresh();

      if (mounted) {
        context.go('/analysis/${proj.projectId}', extra: {
          'preference': _preference,
          'denoising_model': _modelPref,
          'denoising_strength': _preference == 'advanced' ? _denoiseStrength : null,
          'background_strength': _preference == 'advanced' ? _bgStrength : null,
          'plate_solving': _enablePlateSolving,
          'preserve_linear_fits': _preserveLinearFits,
        });
      }
    } catch (e) {
      setState(() => _errorText = 'Upload failed: $e');
    } finally {
      if (mounted) setState(() => _uploading = false);
    }
  }

  @override
  Widget build(BuildContext context) {
    final totalBytes = _scienceFiles.fold<int>(0, (s, f) => s + f.sizeBytes);
    final detectedExts = _scienceFiles.map((f) => f.extension.toUpperCase()).toSet().toList()..sort();

    return Scaffold(
      appBar: AppBar(title: const Text('New Processing')),
      body: ListView(
        padding: const EdgeInsets.all(20),
        children: [
          SegmentedButton<String>(
            segments: const [
              ButtonSegment(value: 'single', label: Text('Single Image'), icon: Icon(Icons.image_outlined)),
              ButtonSegment(value: 'folder', label: Text('Entire Folder'), icon: Icon(Icons.folder_outlined)),
            ],
            selected: {_mode},
            onSelectionChanged: _uploading
                ? null
                : (s) => setState(() {
                      _mode = s.first;
                      _scienceFiles.clear();
                      _unsupportedFiles.clear();
                      _folderName = null;
                    }),
          ),
          const SizedBox(height: 16),

          if (_mode == 'single') ...[
            Card(
              child: Padding(
                padding: const EdgeInsets.all(16),
                child: Column(
                  crossAxisAlignment: CrossAxisAlignment.start,
                  children: [
                    const Text('Upload a Single Image', style: TextStyle(fontWeight: FontWeight.w600, fontSize: 15)),
                    const SizedBox(height: 6),
                    const Text(
                      'Supports JPG, JPEG, PNG, FIT, FITS, and FTS. FITS previews are generated safely by the backend after upload.',
                      style: TextStyle(fontSize: 12, color: CosmoColors.textSecondary),
                    ),
                    const SizedBox(height: 12),
                    OutlinedButton.icon(
                      onPressed: _uploading ? null : _pickSingle,
                      icon: const Icon(Icons.attach_file),
                      label: Text(_scienceFiles.isEmpty ? 'Choose Astronomical File' : 'Change File'),
                    ),
                    if (_scienceFiles.isNotEmpty) ...[
                      const SizedBox(height: 12),
                      ListTile(
                        contentPadding: EdgeInsets.zero,
                        leading: Icon(
                          _scienceFiles.first.isFits ? Icons.science_outlined : Icons.photo_outlined,
                          color: CosmoColors.cyanAccent,
                        ),
                        title: Text(_scienceFiles.first.name),
                        subtitle: Text(
                          '${formatBytes(_scienceFiles.first.sizeBytes)} • ${_scienceFiles.first.extension.toUpperCase()}',
                          style: const TextStyle(fontSize: 12, color: CosmoColors.textSecondary),
                        ),
                      ),
                    ],
                  ],
                ),
              ),
            ),
          ] else ...[
            Card(
              child: Padding(
                padding: const EdgeInsets.all(16),
                child: Column(
                  crossAxisAlignment: CrossAxisAlignment.start,
                  children: [
                    const Text('Upload an Entire Folder', style: TextStyle(fontWeight: FontWeight.w600, fontSize: 15)),
                    const SizedBox(height: 6),
                    const Text(
                      'Uses Storage Access Framework on Android to stream exposures without loading the entire folder into memory.',
                      style: TextStyle(fontSize: 12, color: CosmoColors.textSecondary),
                    ),
                    const SizedBox(height: 12),
                    Wrap(
                      spacing: 8,
                      runSpacing: 8,
                      children: [
                        ElevatedButton.icon(
                          onPressed: _uploading ? null : _pickFolder,
                          icon: const Icon(Icons.folder_open),
                          label: const Text('Select Folder'),
                        ),
                        OutlinedButton(
                          onPressed: _uploading ? null : _pickMultiFallback,
                          child: const Text('Multi-File Fallback'),
                        ),
                        OutlinedButton(
                          onPressed: _uploading ? null : _pickZipFallback,
                          child: const Text('ZIP Dataset'),
                        ),
                      ],
                    ),
                    if (_folderName != null) ...[
                      const SizedBox(height: 14),
                      Text('Folder: $_folderName', style: const TextStyle(fontWeight: FontWeight.w600)),
                      const SizedBox(height: 4),
                      Text(
                        '${_scienceFiles.length} supported file(s) • ${formatBytes(totalBytes)} • Formats: ${detectedExts.join(", ")}',
                        style: const TextStyle(fontSize: 12, color: CosmoColors.textSecondary),
                      ),
                      if (_unsupportedFiles.isNotEmpty)
                        Text(
                          '${_unsupportedFiles.length} unsupported/ignored file(s) skipped',
                          style: const TextStyle(fontSize: 12, color: CosmoColors.warning),
                        ),
                      const SizedBox(height: 8),
                      ConstrainedBox(
                        constraints: const BoxConstraints(maxHeight: 160),
                        child: ListView.builder(
                          shrinkWrap: true,
                          itemCount: _scienceFiles.length,
                          itemBuilder: (ctx, i) {
                            final item = _scienceFiles[i];
                            return ListTile(
                              dense: true,
                              contentPadding: EdgeInsets.zero,
                              title: Text(item.relativePath, overflow: TextOverflow.ellipsis),
                              subtitle: Text(formatBytes(item.sizeBytes), style: const TextStyle(fontSize: 11)),
                              trailing: IconButton(
                                icon: const Icon(Icons.close, size: 18),
                                onPressed: _uploading
                                    ? null
                                    : () => setState(() => _scienceFiles.removeAt(i)),
                              ),
                            );
                          },
                        ),
                      ),
                    ],
                  ],
                ),
              ),
            ),
          ],

          const SizedBox(height: 14),
          Card(
            child: ExpansionTile(
              title: Text(
                'Calibration Files — Optional (${_calibrationFiles.length})',
                style: const TextStyle(fontWeight: FontWeight.w600, fontSize: 14),
              ),
              subtitle: const Text(
                'Master Dark, Master Flat, Master Bias, or calibration folder',
                style: TextStyle(fontSize: 12, color: CosmoColors.textSecondary),
              ),
              childrenPadding: const EdgeInsets.fromLTRB(16, 0, 16, 16),
              children: [
                Wrap(
                  spacing: 8,
                  runSpacing: 8,
                  children: [
                    OutlinedButton(onPressed: () => _pickCalibrationFile('master_dark'), child: const Text('+ Master Dark')),
                    OutlinedButton(onPressed: () => _pickCalibrationFile('master_flat'), child: const Text('+ Master Flat')),
                    OutlinedButton(onPressed: () => _pickCalibrationFile('master_bias'), child: const Text('+ Master Bias')),
                    OutlinedButton(onPressed: _pickCalibrationFolder, child: const Text('+ Calibration Folder')),
                  ],
                ),
                if (_calibrationFiles.isNotEmpty)
                  ..._calibrationFiles.asMap().entries.map(
                        (e) => ListTile(
                          dense: true,
                          contentPadding: EdgeInsets.zero,
                          title: Text(e.value.name),
                          subtitle: Text('Role: ${e.value.role}'),
                          trailing: IconButton(
                            icon: const Icon(Icons.close, size: 18),
                            onPressed: () => setState(() => _calibrationFiles.removeAt(e.key)),
                          ),
                        ),
                      ),
              ],
            ),
          ),

          const SizedBox(height: 14),
          TextField(
            controller: _projectNameCtrl,
            decoration: const InputDecoration(
              labelText: 'Project name',
              hintText: 'e.g., Wizard Nebula Session 1',
            ),
          ),
          const SizedBox(height: 12),
          TextField(
            controller: _targetHintCtrl,
            decoration: const InputDecoration(
              labelText: 'Celestial object name, if known (optional)',
              hintText: 'Examples: M31, M104, Wizard Nebula',
            ),
          ),

          const SizedBox(height: 16),
          const Text('Processing Preference', style: TextStyle(fontWeight: FontWeight.w600)),
          const SizedBox(height: 8),
          RadioGroup<String>(
            groupValue: _preference,
            onChanged: (v) {
              if (v != null && !_uploading) setState(() => _preference = v);
            },
            child: Column(
              children: const [
                RadioListTile<String>(
                  value: 'auto',
                  title: Text('Auto — Recommended'),
                  subtitle: Text('No astronomy knowledge needed; adapts to your image automatically.'),
                ),
                RadioListTile<String>(
                  value: 'conservative',
                  title: Text('Conservative — Maximum detail preservation'),
                  subtitle: Text('Gentler noise reduction and background correction.'),
                ),
                RadioListTile<String>(
                  value: 'advanced',
                  title: Text('Advanced — Optional settings'),
                  subtitle: Text('Customize restoration strength, plate solving, and linear FITS export.'),
                ),
              ],
            ),
          ),

          if (_preference == 'advanced') ...[
            Card(
              child: Padding(
                padding: const EdgeInsets.all(14),
                child: Column(
                  crossAxisAlignment: CrossAxisAlignment.start,
                  children: [
                    Text('Denoising Strength: ${_denoiseStrength.toStringAsFixed(2)}'),
                    Slider(
                      value: _denoiseStrength,
                      min: 0.0,
                      max: 0.85,
                      onChanged: (v) => setState(() => _denoiseStrength = v),
                    ),
                    Text('Background Correction Strength: ${_bgStrength.toStringAsFixed(2)}'),
                    Slider(
                      value: _bgStrength,
                      min: 0.0,
                      max: 1.0,
                      onChanged: (v) => setState(() => _bgStrength = v),
                    ),
                    DropdownButtonFormField<String>(
                      initialValue: _modelPref,
                      decoration: const InputDecoration(labelText: 'Model preference'),
                      items: const [
                        DropdownMenuItem(value: 'auto', child: Text('Auto (GraXpert / Classical fallback)')),
                        DropdownMenuItem(value: 'graxpert', child: Text('GraXpert AI')),
                        DropdownMenuItem(value: 'classical', child: Text('Classical Masked NLM')),
                        DropdownMenuItem(value: 'custom_unet', child: Text('Custom Residual U-Net (if validated)')),
                      ],
                      onChanged: (v) => setState(() => _modelPref = v ?? 'auto'),
                    ),
                    SwitchListTile(
                      value: _enablePlateSolving,
                      onChanged: (v) => setState(() => _enablePlateSolving = v),
                      title: const Text('Attempt online plate solving'),
                    ),
                    SwitchListTile(
                      value: _preserveLinearFits,
                      onChanged: (v) => setState(() => _preserveLinearFits = v),
                      title: const Text('Export preserved linear FITS'),
                    ),
                  ],
                ),
              ),
            ),
          ],

          if (_errorText != null) ...[
            const SizedBox(height: 12),
            Text(_errorText!, style: const TextStyle(color: CosmoColors.danger, fontSize: 13)),
          ],

          if (_uploading && _uploadProgress != null) ...[
            const SizedBox(height: 14),
            LinearProgressIndicator(value: _uploadProgress!.overallFraction),
            const SizedBox(height: 6),
            Text(
              'Uploading ${_uploadProgress!.currentFileIndex + 1}/${_uploadProgress!.totalFiles}: ${_uploadProgress!.currentFileName}',
              style: const TextStyle(fontSize: 12, color: CosmoColors.textSecondary),
            ),
          ],

          const SizedBox(height: 20),
          ElevatedButton(
            onPressed: _uploading ? null : _uploadAndAnalyze,
            child: Text(_uploading ? 'Uploading & Analysing...' : 'Upload & Analyse Dataset'),
          ),
        ],
      ),
    );
  }
}
