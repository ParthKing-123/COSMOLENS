import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:go_router/go_router.dart';

import '../../core/theme/cosmo_theme.dart';
import '../../providers/app_providers.dart';

class ProjectsScreen extends ConsumerWidget {
  const ProjectsScreen({super.key});

  @override
  Widget build(BuildContext context, WidgetRef ref) {
    final projectsAsync = ref.watch(projectsProvider);
    final api = ref.read(apiServiceProvider);

    return Scaffold(
      appBar: AppBar(
        title: const Text('Project History'),
        actions: [
          IconButton(
            icon: const Icon(Icons.refresh),
            onPressed: () => ref.read(projectsProvider.notifier).refresh(),
          ),
        ],
      ),
      body: projectsAsync.when(
        data: (projects) {
          if (projects.isEmpty) {
            return const Center(
              child: Text(
                'No projects yet. Start a new processing job from Home.',
                style: TextStyle(color: CosmoColors.textSecondary),
              ),
            );
          }
          return ListView.separated(
            padding: const EdgeInsets.all(16),
            itemCount: projects.length,
            separatorBuilder: (_, _) => const SizedBox(height: 10),
            itemBuilder: (ctx, i) {
              final p = projects[i];
              return Card(
                child: ListTile(
                  leading: Container(
                    width: 48,
                    height: 48,
                    decoration: BoxDecoration(
                      color: CosmoColors.surfaceElevated,
                      borderRadius: BorderRadius.circular(10),
                    ),
                    clipBehavior: Clip.antiAlias,
                    child: p.thumbnailArtifactId != null
                        ? Image.network(
                            api.artifactUrl('/api/v1/artifacts/${p.thumbnailArtifactId}'),
                            fit: BoxFit.cover,
                            errorBuilder: (_, _, _) => const Icon(Icons.auto_awesome),
                          )
                        : const Icon(Icons.auto_awesome, color: CosmoColors.lightPurple),
                  ),
                  title: Text(p.name, style: const TextStyle(fontWeight: FontWeight.w600)),
                  subtitle: Text(
                    '${p.status} • ${p.fileCount} files • ${p.identifiedTarget ?? p.targetHint ?? "Unidentified"}',
                    style: const TextStyle(fontSize: 12, color: CosmoColors.textSecondary),
                  ),
                  trailing: IconButton(
                    icon: const Icon(Icons.delete_outline, color: CosmoColors.danger),
                    onPressed: () async {
                      await ref.read(projectsProvider.notifier).deleteProject(p.projectId);
                    },
                  ),
                  onTap: () {
                    if (p.status == 'completed') {
                      context.push('/results/${p.projectId}');
                    } else if (p.latestJobId != null &&
                        (p.status == 'queued' || p.status == 'processing')) {
                      context.push('/processing/${p.projectId}/${p.latestJobId}');
                    } else {
                      context.push('/analysis/${p.projectId}');
                    }
                  },
                ),
              );
            },
          );
        },
        loading: () => const Center(child: CircularProgressIndicator()),
        error: (e, _) => Center(child: Text('Unable to fetch projects: $e')),
      ),
    );
  }
}
