import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';

import 'package:cosmolens_mobile/app.dart';
import 'package:cosmolens_mobile/core/constants/app_constants.dart';
import 'package:cosmolens_mobile/features/upload/upload_screen.dart';
import 'package:cosmolens_mobile/models/cosmo_models.dart';
import 'package:cosmolens_mobile/providers/app_providers.dart';

void main() {
  testWidgets('Home screen renders CosmoLens branding and upload entry points', (tester) async {
    await tester.pumpWidget(
      ProviderScope(
        overrides: [
          projectsProvider.overrideWith((ref) => _FakeProjectsNotifier(ref.read(apiServiceProvider))),
        ],
        child: const CosmoLensApp(),
      ),
    );
    await tester.pumpAndSettle();

    expect(find.text('CosmoLens'), findsOneWidget);
    expect(find.text('New Processing'), findsOneWidget);
    expect(find.text('Single Image'), findsOneWidget);
    expect(find.text('Entire Folder'), findsOneWidget);
  });

  testWidgets('Upload screen switches between single and folder modes cleanly', (tester) async {
    await tester.pumpWidget(
      const ProviderScope(
        child: MaterialApp(home: UploadScreen(initialMode: 'single')),
      ),
    );
    await tester.pumpAndSettle();

    expect(find.text('Upload a Single Image'), findsOneWidget);
    await tester.tap(find.text('Entire Folder'));
    await tester.pumpAndSettle();
    expect(find.text('Upload an Entire Folder'), findsOneWidget);
  });

  test('JobStatusModel and formatBytes parse correctly', () {
    final job = JobStatusModel.fromJson({
      'job_id': 'job_1',
      'project_id': 'proj_1',
      'status': 'running',
      'stage': 'stacking',
      'progress': null,
      'completed_frames': 12,
      'total_frames': 40,
      'message': 'Stacking frames',
    });
    expect(job.isTerminal, isFalse);
    expect(job.completedFrames, 12);
    expect(formatBytes(1536), '1.5 KB');
  });
}

class _FakeProjectsNotifier extends ProjectsNotifier {
  _FakeProjectsNotifier(super.api) {
    state = const AsyncValue.data([]);
  }

  @override
  Future<void> refresh() async {
    state = const AsyncValue.data([]);
  }
}
