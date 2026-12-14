// Google Apps Script: the things GitHub can't do on its own for lrg-dashboard.
//   1. Fire daily.yml at 9:00 sharp, Ottawa time (GitHub cron is UTC only and arrives hours late).
//   2. Fire forecast_pm.yml at 14:15 Ottawa time. Its GitHub cron (18:15 UTC) arrived 9-14 h late
//      every day from 2026-12-09 on, past midnight EST, so the workflow skipped itself and no
//      post-DAM forecast was made.
//   3. Serve a URL the site's "Refresh Real-Time" button can hit to fire refresh_rtm.yml.
// Setup: see ops/README.md. Script properties: GITHUB_TOKEN (fine-grained PAT, Actions: write).

const OWNER = 'lulopdz';
const REPO = 'lrg-dashboard';
// Project timezone must be America/Toronto (File > Project settings).
const DAILY_HOUR = 9;
// 14:15 Ottawa time is 13:15 EST in summer and 14:15 EST in winter: always after IESO
// publishes tomorrow's DAM (~12:35 EST).
const POST_DAM_HOUR = 14;
const POST_DAM_MINUTE = 15;

function dispatch(workflow) {
  const token = PropertiesService.getScriptProperties().getProperty('GITHUB_TOKEN');
  const res = UrlFetchApp.fetch(
    `https://api.github.com/repos/${OWNER}/${REPO}/actions/workflows/${workflow}/dispatches`, {
      method: 'post',
      contentType: 'application/json',
      headers: { Authorization: `Bearer ${token}`, Accept: 'application/vnd.github+json' },
      payload: JSON.stringify({ ref: 'main' }),
      muteHttpExceptions: true,
    });
  return res.getResponseCode();  // 204 = accepted
}

// Button endpoint (deployed as a web app, "Anyone"). GET so a plain link works too.
function doGet() {
  const code = dispatch('refresh_rtm.yml');
  return ContentService.createTextOutput(code === 204 ? 'Refresh Real-Time requested' : `GitHub said ${code}`);
}

// 9:00 run. Exact-minute triggers only exist as one-shots, so each run re-arms tomorrow's
// inside finally so a transient dispatch error never breaks the chain.
// A rejected dispatch (e.g. 401/403 from an expired token) throws, so the execution shows as
// Failed and Google emails the owner; without it the run would look Completed.
function runDaily() {
  try {
    dispatchOrThrow('daily.yml');
  } finally {
    armDaily();
  }
}

// Post-DAM run, same one-shot pattern as runDaily.
function runPostDam() {
  try {
    dispatchOrThrow('forecast_pm.yml');
  } finally {
    armPostDam();
  }
}

function dispatchOrThrow(workflow) {
  const code = dispatch(workflow);
  if (code !== 204) throw new Error(`GitHub dispatch of ${workflow} failed: HTTP ${code}`);
}

function armDaily() {
  armOneShot('runDaily', DAILY_HOUR, 0);
}

function armPostDam() {
  armOneShot('runPostDam', POST_DAM_HOUR, POST_DAM_MINUTE);
}

// Replaces any trigger of `handler` with one for the next hour:minute (today if still ahead).
function armOneShot(handler, hour, minute) {
  ScriptApp.getProjectTriggers()
    .filter(t => t.getHandlerFunction() === handler)
    .forEach(t => ScriptApp.deleteTrigger(t));
  const next = new Date();
  next.setHours(hour, minute, 0, 0);
  if (next <= new Date()) next.setDate(next.getDate() + 1);
  ScriptApp.newTrigger(handler).timeBased().at(next).create();
}

// Self-healing backup: run armBackupOnce() once in the editor to add an 8:00 AM daily check
// that re-arms both one-shots if Google ever drops one (e.g. around DST changes).
function ensureDailyArmed() {
  // Always recreate today's one-shots (recovers even if a stale un-fired trigger sits in Triggers).
  armDaily();
  armPostDam();
}

function armBackupOnce() {
  ScriptApp.getProjectTriggers()
    .filter(t => t.getHandlerFunction() === 'ensureDailyArmed')
    .forEach(t => ScriptApp.deleteTrigger(t));
  ScriptApp.newTrigger('ensureDailyArmed')
    .timeBased()
    .everyDays(1)
    .atHour(DAILY_HOUR - 1)
    .create();
  ensureDailyArmed();
}
