# ops: disparadores externos

GitHub Actions no puede ni correr a una hora fija de Ottawa (cron solo en UTC, y llega tarde: entre el 11 y el 17/09/2026, 3 a 6 h cada día; desde el 09/12/2026 el de `forecast_pm.yml`, 9 a 14 h) ni exponer un botón que dispare un workflow sin pasar por la página de Actions. `refresh_trigger.gs` resuelve las dos cosas desde una cuenta de Google.

## Despliegue (una vez, ~10 min)

1. **Token**: GitHub > Settings > Developer settings > Fine-grained tokens > Generate. Repo: `lrg-dashboard`. Permiso: *Actions: Read and write*. Copiar el token.
2. **Script**: [script.google.com](https://script.google.com) > Nuevo proyecto > pegar `refresh_trigger.gs`.
   - Project settings > Time zone: **America/Toronto**.
   - Project settings > Script properties: `GITHUB_TOKEN` = el token.
3. **9:00 y 14:15 diarios**: en el editor, ejecutar `armBackupOnce` una vez (autorizar cuando lo pida). Esto deja tres triggers en *Triggers*: `ensureDailyArmed` (todos los días ~8:00 AM, re-arma las dos corridas si Google perdió alguna), `runDaily` (one-shot para las 9:00 en punto, dispara `daily.yml`) y `runPostDam` (one-shot para las 14:15, dispara `forecast_pm.yml`). Cada one-shot se re-arma solo en un `finally`.
   - **Al actualizar el script** (pegar la versión nueva sobre la vieja): volver a ejecutar `armBackupOnce` una vez para que aparezca `runPostDam`. El web app del botón no hace falta redeployarlo.
4. **Botón**: Deploy > New deployment > Web app. Execute as: *Me*. Who has access: *Anyone*. Copiar la URL `.../exec`.
5. **Variable**: GitHub > repo > Settings > Secrets and variables > Actions > Variables > `REFRESH_RT_URL` = esa URL. El sitio la incorpora en la siguiente regeneración; hasta entonces el botón abre la página de Actions.

## Notas

- La URL del botón queda en el HTML público: quien la tenga puede pedir un refresh. Solo dispara `refresh_rtm.yml`, que no acepta parámetros y se encola con el grupo de concurrency, así que lo peor es una corrida de más, que cuesta 1 de los 250 requests mensuales de GridStatus; si aparecen refreshes que nadie pidió, redeployar el web app para cambiar la URL.
- Si el token expira, `dispatch` devuelve 401/403: el botón lo muestra y la corrida de las 9:00 sale *Failed* en *Executions* (Google manda un mail con el error). Renovarlo en Script properties.
- Los crons de `forecast_pm.yml` (18:15 y 20:15 UTC) también quedan como respaldo: si llegan pasada la medianoche EST se saltan solos.
- El cron `0 15 * * *` de `daily.yml` queda como respaldo por si el trigger de Apps Script falla: corre después de las 9:00 y, si ese día ya hubo un run por `workflow_dispatch`, no descarga nada (cada descarga completa son 5 de los 250 requests mensuales de GridStatus).
