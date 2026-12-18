library;

import 'dart:js_interop';

import 'data.dart';
import 'fp_async.dart';
import 'host.dart';

JSAny? loadSource(JSAny? source, JSAny? sourceOptions) {
  final start = dateNow();
  final loaded = newPromise(
    ((JSFunction resolve, JSFunction reject) {
      awaitIfAsyncCall(source, jsNull, [sourceOptions], (ok, value) {
        final elapsed = dateNow() - start;
        resolve1(
          resolve,
          (() {
            if (!ok || !isFunction(value)) {
              return promiseResolve(component(ok, value, elapsed));
            }
            return newPromise(
              ((JSFunction finish, JSFunction reject) {
                final getStart = dateNow();
                awaitIfAsyncCall(value, jsUndefined, [], (success, result) {
                  resolve1(
                    finish,
                    component(success, result, elapsed + dateNow() - getStart),
                  );
                });
              }).toJS,
            );
          }).toJS,
        );
      });
    }).toJS,
  );
  suppress(loaded);
  return (() => then1(
    loaded,
    ((JSFunction get) => get.callAsFunction()).toJS,
  )).toJS;
}

JSAny? component(bool ok, JSAny? value, double duration) {
  final result = jsObject();
  setp(result, ok ? 'value' : 'error', value);
  setp(result, 'duration', duration.toJS);
  return result;
}

JSAny? loadSources(
  JSAny? sources,
  JSAny? sourceOptions,
  JSAny? excludeSources, [
  JSAny? loopRelease,
]) {
  final interval = loopRelease.isUndefinedOrNull
      ? loopReleaseInterval
      : jsNumber(loopRelease);
  final keys = objectKeys(sources);
  final included = jsArray();
  for (var i = 0; i < keys.length; i++) {
    final key = jsIndex(keys, i);
    if (excludes(excludeSources, key)) {
      jsPush(included, key);
    }
  }

  final sourceGettersPromise = suppress(
    futureToPromise(() async {
      return await mapWithBreaks(included, (sourceKey, _) {
        return loadSource(getp(sources, jsString(sourceKey)), sourceOptions);
      }, interval);
    }()),
  );

  return dartFun0('', () {
    return futureToPromise(() async {
      final sourceGetters = await _awaitJs(sourceGettersPromise);
      final componentPromises = await mapWithBreaks(
        sourceGetters as JSArray<JSAny?>,
        (sourceGetter, _) {
          return suppress(jsCall(sourceGetter, jsUndefined));
        },
        interval,
      );
      return await _awaitJs(
        then1(
          promiseAll(componentPromises),
          ((JSAny? values) {
            final result = jsObject();
            for (var i = 0; i < jsLength(included); i++) {
              setp(result, jsString(jsIndex(included, i)), jsIndex(values, i));
            }
            return result;
          }).toJS,
        ),
      );
    }());
  });
}

JSAny? transformSource(JSAny? source, JSAny? transformValue) {
  JSAny? map(JSAny? value, JSFunction transform) => isPromise(value)
      ? then1(value, transform)
      : transform.callAsFunction(jsUndefined, value);

  final transform = transformValue as JSFunction;
  final onLoad = ((JSAny? value) {
    if (!isFunction(value)) return transform.callAsFunction(jsUndefined, value);
    return (() => map(jsCall(value, jsUndefined), transform)).toJS;
  }).toJS;
  return ((JSAny? options) => map(
    jsCall(source, jsUndefined, [options]),
    onLoad,
  )).toJS;
}

JSAny? loadSourcesExport(
  JSAny? sources,
  JSAny? sourceOptions,
  JSAny? excludeSources,
  JSAny? loopRelease,
) {
  return loadSources(
    sources.isUndefinedOrNull ? jsObject() : sources,
    sourceOptions.isUndefinedOrNull ? jsObject() : sourceOptions,
    excludeSources.isUndefinedOrNull ? jsArray() : excludeSources,
    loopRelease,
  );
}

Future<JSAny?> _awaitJs(JSAny? promise) async {
  if (!isPromise(promise)) return promise;
  return (promise as JSPromise<JSAny?>).toDart;
}
