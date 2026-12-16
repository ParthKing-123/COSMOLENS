import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';

import '../../core/constants/app_constants.dart';
import '../../core/theme/cosmo_theme.dart';
import '../../providers/app_providers.dart';

class SettingsScreen extends ConsumerStatefulWidget {
  const SettingsScreen({super.key});

  @override
  ConsumerState<SettingsScreen> createState() => _SettingsScreenState();
}

class _SettingsScreenState extends ConsumerState<SettingsScreen> {
  late TextEditingController _urlCtrl;
  Map<String, dynamic>? _capabilities;
  String? _connectionError;
  bool _testing = false;
  int _localUsageBytes = 0;

  @override
  void initState() {
    super.initState();
    _urlCtrl = TextEditingController(text: ref.read(appSettingsProvider).backendUrl);
    _checkBackend();
    _refreshStorage();
  }

  @override
  void dispose() {
    _urlCtrl.dispose();
    super.dispose();
  }

  Future<void> _checkBackend() async {
    setState(() {
      _testing = true;
      _connectionError = null;
    });
    try {
      final caps = await ref.read(apiServiceProvider).getCapabilities();
      if (mounted) {
        setState(() {
          _capabilities = caps;
          _connectionError = null;
          _testing = false;
        });
      }
    } catch (e) {
      if (mounted) {
        setState(() {
          _capabilities = null;
          _connectionError = e.toString();
          _testing = false;
        });
      }
    }
  }

  Future<void> _refreshStorage() async {
    final used = await ref.read(downloadServiceProvider).computeLocalExportUsageBytes();
    if (mounted) setState(() => _localUsageBytes = used);
  }

  @override
  Widget build(BuildContext context) {
    final settings = ref.watch(appSettingsProvider);
    final notifier = ref.read(appSettingsProvider.notifier);

    return Scaffold(
      appBar: AppBar(title: const Text('Settings')),
      body: ListView(
        padding: const EdgeInsets.all(20),
        children: [
          Card(
            child: Padding(
              padding: const EdgeInsets.all(16),
              child: Column(
                crossAxisAlignment: CrossAxisAlignment.start,
                children: [
                  const Text('Backend Server Connection',
                      style: TextStyle(fontWeight: FontWeight.w600, fontSize: 15)),
                  const SizedBox(height: 6),
                  const Text(
                    'Deployed Render Cloud: https://your-app.onrender.com\n'
                    'Windows PC (local): http://127.0.0.1:8000\n'
                    'Android emulator: http://10.0.2.2:8000',
                    style: TextStyle(fontSize: 12, color: CosmoColors.textSecondary),
                  ),
                  const SizedBox(height: 8),
                  Wrap(
                    spacing: 8,
                    runSpacing: 6,
                    children: [
                      ActionChip(
                        label: const Text('Local PC (127.0.0.1)', style: TextStyle(fontSize: 11)),
                        onPressed: () => setState(() => _urlCtrl.text = 'http://127.0.0.1:8000'),
                      ),
                      ActionChip(
                        label: const Text('Emulator (10.0.2.2)', style: TextStyle(fontSize: 11)),
                        onPressed: () => setState(() => _urlCtrl.text = 'http://10.0.2.2:8000'),
                      ),
                    ],
                  ),
                  const SizedBox(height: 12),
                  TextField(
                    controller: _urlCtrl,
                    decoration: const InputDecoration(labelText: 'Backend URL'),
                  ),
                  const SizedBox(height: 10),
                  Row(
                    children: [
                      ElevatedButton(
                        onPressed: _testing
                            ? null
                            : () async {
                                await notifier.setBackendUrl(_urlCtrl.text);
                                await _checkBackend();
                                await ref.read(projectsProvider.notifier).refresh();
                              },
                        child: Text(_testing ? 'Testing...' : 'Save & Test'),
                      ),
                      const SizedBox(width: 12),
                      Text(
                        _capabilities != null ? 'Connected' : 'Offline',
                        style: TextStyle(
                          color: _capabilities != null ? CosmoColors.success : CosmoColors.warning,
                          fontWeight: FontWeight.w600,
                        ),
                      ),
                    ],
                  ),
                  if (_connectionError != null) ...[
                    const SizedBox(height: 8),
                    Text(
                      'Connection error: $_connectionError',
                      style: const TextStyle(fontSize: 11, color: CosmoColors.warning),
                    ),
                  ],
                  if (_capabilities != null) ...[
                    const SizedBox(height: 10),
                    Builder(builder: (_) {
                      final sirilMap = _capabilities!['siril'] as Map?;
                      final gxMap = _capabilities!['graxpert'] as Map?;
                      final astroMap = _capabilities!['astrometry'] as Map?;
                      final sirilStatus = sirilMap?['available'] == true
                          ? '${sirilMap?['version'] ?? 'Available'}'
                          : 'Unavailable';
                      final gxStatus = gxMap?['available'] == true
                          ? 'Ready'
                          : 'Unavailable (classical fallback)';
                      final astroStatus = astroMap?['configured'] == true ? 'Yes' : 'No';
                      return Text(
                        'Siril: $sirilStatus\n'
                        'GraXpert AI: $gxStatus\n'
                        'Astrometry configured on server: $astroStatus',
                        style: const TextStyle(fontSize: 12, color: CosmoColors.textSecondary),
                      );
                    }),
                  ],
                ],
              ),
            ),
          ),
          const SizedBox(height: 14),
          Card(
            child: Padding(
              padding: const EdgeInsets.all(16),
              child: Column(
                crossAxisAlignment: CrossAxisAlignment.start,
                children: [
                  DropdownButtonFormField<String>(
                    initialValue: settings.defaultMode,
                    decoration: const InputDecoration(labelText: 'Default Processing Preference'),
                    items: const [
                      DropdownMenuItem(value: 'auto', child: Text('Auto — Recommended')),
                      DropdownMenuItem(value: 'conservative', child: Text('Conservative')),
                      DropdownMenuItem(value: 'advanced', child: Text('Advanced')),
                    ],
                    onChanged: (v) {
                      if (v != null) notifier.setDefaultMode(v);
                    },
                  ),
                  const SizedBox(height: 12),
                  DropdownButtonFormField<String>(
                    initialValue: settings.downloadFormat,
                    decoration: const InputDecoration(labelText: 'Preferred Download Format'),
                    items: const [
                      DropdownMenuItem(value: 'png', child: Text('PNG (Lossless display)')),
                      DropdownMenuItem(value: 'jpeg', child: Text('JPEG (Compact shareable)')),
                      DropdownMenuItem(value: 'tiff', child: Text('16-bit TIFF')),
                      DropdownMenuItem(value: 'fits', child: Text('Linear Scientific FITS')),
                    ],
                    onChanged: (v) {
                      if (v != null) notifier.setDownloadFormat(v);
                    },
                  ),
                  const SizedBox(height: 8),
                  SwitchListTile(
                    contentPadding: EdgeInsets.zero,
                    value: settings.plateSolvingConsent,
                    onChanged: notifier.setPlateSolvingConsent,
                    title: const Text('Allow online plate solving'),
                    subtitle: const Text(
                      'Sends detected star coordinates to backend-configured Astrometry.net for target lookup.',
                      style: TextStyle(fontSize: 12),
                    ),
                  ),
                ],
              ),
            ),
          ),
          const SizedBox(height: 14),
          Card(
            child: ListTile(
              title: const Text('Local Export Storage'),
              subtitle: Text('Used: ${formatBytes(_localUsageBytes)}'),
              trailing: TextButton(
                onPressed: () async {
                  await ref.read(downloadServiceProvider).clearLocalExports();
                  await _refreshStorage();
                },
                child: const Text('Clear'),
              ),
            ),
          ),
          const SizedBox(height: 14),
          const Card(
            child: Padding(
              padding: EdgeInsets.all(16),
              child: Column(
                crossAxisAlignment: CrossAxisAlignment.start,
                children: [
                  Text('About CosmoLens', style: TextStyle(fontWeight: FontWeight.w600, fontSize: 15)),
                  SizedBox(height: 6),
                  Text(
                    'CosmoLens v0.1.0\nRefine the Signal. Reveal the Cosmos.\nCore Philosophy: Enhance, Not Invent.',
                    style: TextStyle(fontSize: 12, color: CosmoColors.textSecondary, height: 1.5),
                  ),
                ],
              ),
            ),
          ),
        ],
      ),
    );
  }
}
