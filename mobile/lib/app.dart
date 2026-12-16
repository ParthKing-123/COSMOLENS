import 'package:flutter/material.dart';
import 'package:go_router/go_router.dart';

import 'core/theme/cosmo_theme.dart';
import 'features/analysis/analysis_screen.dart';
import 'features/home/home_screen.dart';
import 'features/processing/processing_screen.dart';
import 'features/projects/projects_screen.dart';
import 'features/results/results_screen.dart';
import 'features/settings/settings_screen.dart';
import 'features/upload/upload_screen.dart';

final _rootNavigatorKey = GlobalKey<NavigatorState>();

final cosmoRouter = GoRouter(
  navigatorKey: _rootNavigatorKey,
  initialLocation: '/',
  routes: [
    StatefulShellRoute.indexedStack(
      builder: (context, state, navigationShell) {
        return Scaffold(
          body: navigationShell,
          bottomNavigationBar: NavigationBar(
            selectedIndex: navigationShell.currentIndex,
            onDestinationSelected: (idx) => navigationShell.goBranch(idx),
            destinations: const [
              NavigationDestination(icon: Icon(Icons.home_outlined), label: 'Home'),
              NavigationDestination(icon: Icon(Icons.history_outlined), label: 'Projects'),
              NavigationDestination(icon: Icon(Icons.settings_outlined), label: 'Settings'),
            ],
          ),
        );
      },
      branches: [
        StatefulShellBranch(
          routes: [
            GoRoute(path: '/', builder: (_, _) => const HomeScreen()),
          ],
        ),
        StatefulShellBranch(
          routes: [
            GoRoute(path: '/projects', builder: (_, _) => const ProjectsScreen()),
          ],
        ),
        StatefulShellBranch(
          routes: [
            GoRoute(path: '/settings', builder: (_, _) => const SettingsScreen()),
          ],
        ),
      ],
    ),
    GoRoute(
      parentNavigatorKey: _rootNavigatorKey,
      path: '/upload',
      builder: (_, state) => UploadScreen(
        initialMode: state.uri.queryParameters['mode'] ?? 'single',
      ),
    ),
    GoRoute(
      parentNavigatorKey: _rootNavigatorKey,
      path: '/analysis/:projectId',
      builder: (_, state) => AnalysisScreen(
        projectId: state.pathParameters['projectId']!,
        initialOptions: state.extra as Map<String, dynamic>?,
      ),
    ),
    GoRoute(
      parentNavigatorKey: _rootNavigatorKey,
      path: '/processing/:projectId/:jobId',
      builder: (_, state) => ProcessingScreen(
        projectId: state.pathParameters['projectId']!,
        jobId: state.pathParameters['jobId']!,
      ),
    ),
    GoRoute(
      parentNavigatorKey: _rootNavigatorKey,
      path: '/results/:projectId',
      builder: (_, state) => ResultsScreen(
        projectId: state.pathParameters['projectId']!,
      ),
    ),
  ],
);

class CosmoLensApp extends StatelessWidget {
  const CosmoLensApp({super.key});

  @override
  Widget build(BuildContext context) {
    return MaterialApp.router(
      title: 'CosmoLens',
      debugShowCheckedModeBanner: false,
      theme: buildCosmoTheme(),
      routerConfig: cosmoRouter,
      builder: (context, child) {
        if (child == null) return const SizedBox.shrink();
        return ColoredBox(
          color: CosmoColors.background,
          child: Center(
            child: ConstrainedBox(
              constraints: const BoxConstraints(maxWidth: 920),
              child: child,
            ),
          ),
        );
      },
    );
  }
}
